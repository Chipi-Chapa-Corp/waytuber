use anyhow::{Context, Result};
use std::fs;
use std::path::Path;

pub struct OnnxConvLayer<'a> {
    pub in_c: usize,
    pub out_c: usize,
    pub kernel: usize,
    pub stride: usize,
    pub pad: usize,
    pub weight: &'a [f32],
    pub bias: &'a [f32],
}

pub struct OnnxLinearLayer<'a> {
    pub in_f: usize,
    pub out_f: usize,
    pub weight: &'a [f32],
    pub bias: &'a [f32],
}

pub struct OnnxCnnSpec<'a> {
    pub model_name: &'a str,
    pub input_name: &'a str,
    pub output_name: &'a str,
    pub input_shape: [i64; 4],
    pub output_shape: [i64; 2],
    pub convs: &'a [OnnxConvLayer<'a>],
    pub pool_kernel: usize,
    pub fc1: OnnxLinearLayer<'a>,
    pub fc2: OnnxLinearLayer<'a>,
}

pub fn export_cnn_onnx(spec: &OnnxCnnSpec<'_>, path: &Path) -> Result<()> {
    let bytes = build_onnx_model(spec);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("creating onnx dir {}", parent.display()))?;
    }
    let tmp = path.with_extension("onnx.tmp");
    fs::write(&tmp, &bytes).with_context(|| format!("writing {}", tmp.display()))?;
    fs::rename(&tmp, path).with_context(|| format!("committing {}", path.display()))?;
    Ok(())
}

pub fn build_onnx_model(spec: &OnnxCnnSpec<'_>) -> Vec<u8> {
    let mut graph = Vec::new();
    let mut nodes: Vec<Vec<u8>> = Vec::new();
    let mut inits: Vec<Vec<u8>> = Vec::new();

    let mut cur = spec.input_name.to_string();
    for (idx, c) in spec.convs.iter().enumerate() {
        let w_name = format!("conv{idx}_w");
        let b_name = format!("conv{idx}_b");
        let y_name = format!("conv{idx}_y");
        let r_name = format!("conv{idx}_r");

        inits.push(encode_tensor_f32(
            &w_name,
            &[c.out_c as i64, c.in_c as i64, c.kernel as i64, c.kernel as i64],
            c.weight,
        ));
        inits.push(encode_tensor_f32(&b_name, &[c.out_c as i64], c.bias));

        let k = c.kernel as i64;
        let s = c.stride as i64;
        let p = c.pad as i64;
        let attrs = vec![
            encode_attr_ints("kernel_shape", &[k, k]),
            encode_attr_ints("strides", &[s, s]),
            encode_attr_ints("pads", &[p, p, p, p]),
        ];
        nodes.push(encode_node(
            "Conv",
            &[&cur, &w_name, &b_name],
            &[&y_name],
            &attrs,
        ));
        nodes.push(encode_node("Relu", &[&y_name], &[&r_name], &[]));
        cur = r_name;
    }

    if spec.pool_kernel > 1 {
        let pk = spec.pool_kernel as i64;
        let p_name = "pool_y".to_string();
        let attrs = vec![
            encode_attr_ints("kernel_shape", &[pk, pk]),
            encode_attr_ints("strides", &[pk, pk]),
        ];
        nodes.push(encode_node("AveragePool", &[&cur], &[&p_name], &attrs));
        cur = p_name;
    }

    let flat_name = "flat_y".to_string();
    nodes.push(encode_node(
        "Flatten",
        &[&cur],
        &[&flat_name],
        &[encode_attr_int("axis", 1)],
    ));

    inits.push(encode_tensor_f32(
        "fc1_w",
        &[spec.fc1.out_f as i64, spec.fc1.in_f as i64],
        spec.fc1.weight,
    ));
    inits.push(encode_tensor_f32(
        "fc1_b",
        &[spec.fc1.out_f as i64],
        spec.fc1.bias,
    ));
    nodes.push(encode_node(
        "Gemm",
        &[&flat_name, "fc1_w", "fc1_b"],
        &["fc1_y"],
        &[encode_attr_int("transB", 1)],
    ));
    nodes.push(encode_node("Relu", &["fc1_y"], &["fc1_r"], &[]));

    inits.push(encode_tensor_f32(
        "fc2_w",
        &[spec.fc2.out_f as i64, spec.fc2.in_f as i64],
        spec.fc2.weight,
    ));
    inits.push(encode_tensor_f32(
        "fc2_b",
        &[spec.fc2.out_f as i64],
        spec.fc2.bias,
    ));
    nodes.push(encode_node(
        "Gemm",
        &["fc1_r", "fc2_w", "fc2_b"],
        &[spec.output_name],
        &[encode_attr_int("transB", 1)],
    ));

    for node in &nodes {
        write_bytes_field(&mut graph, 1, node);
    }
    write_str_field(&mut graph, 2, spec.model_name);
    for init in &inits {
        write_bytes_field(&mut graph, 5, init);
    }
    let input_vi = encode_value_info(spec.input_name, &spec.input_shape);
    write_bytes_field(&mut graph, 11, &input_vi);
    let output_vi = encode_value_info(spec.output_name, &spec.output_shape);
    write_bytes_field(&mut graph, 12, &output_vi);

    let mut opset = Vec::new();
    write_str_field(&mut opset, 1, "");
    write_varint_field(&mut opset, 2, 17);

    let mut model = Vec::new();
    write_varint_field(&mut model, 1, 9);
    write_str_field(&mut model, 2, "waytuber");
    write_str_field(&mut model, 3, env!("CARGO_PKG_VERSION"));
    write_bytes_field(&mut model, 7, &graph);
    write_bytes_field(&mut model, 8, &opset);
    model
}

fn encode_node(op_type: &str, inputs: &[&str], outputs: &[&str], attrs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for i in inputs {
        write_str_field(&mut out, 1, i);
    }
    for o in outputs {
        write_str_field(&mut out, 2, o);
    }
    write_str_field(&mut out, 4, op_type);
    for a in attrs {
        write_bytes_field(&mut out, 5, a);
    }
    out
}

fn encode_attr_int(name: &str, val: i64) -> Vec<u8> {
    let mut out = Vec::new();
    write_str_field(&mut out, 1, name);
    write_varint_field(&mut out, 3, val as u64);
    write_varint_field(&mut out, 20, 2);
    out
}

fn encode_attr_ints(name: &str, vals: &[i64]) -> Vec<u8> {
    let mut out = Vec::new();
    write_str_field(&mut out, 1, name);
    for &v in vals {
        write_varint_field(&mut out, 7, v as u64);
    }
    write_varint_field(&mut out, 20, 7);
    out
}

fn encode_tensor_f32(name: &str, dims: &[i64], data: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for &d in dims {
        write_varint_field(&mut out, 1, d as u64);
    }
    write_varint_field(&mut out, 2, 1);
    write_str_field(&mut out, 8, name);
    let mut raw = Vec::with_capacity(data.len() * 4);
    for &v in data {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    write_bytes_field(&mut out, 9, &raw);
    out
}

fn encode_value_info(name: &str, dims: &[i64]) -> Vec<u8> {
    let mut shape = Vec::new();
    for &d in dims {
        let mut dim = Vec::new();
        write_varint_field(&mut dim, 1, d as u64);
        write_bytes_field(&mut shape, 1, &dim);
    }
    let mut tensor_type = Vec::new();
    write_varint_field(&mut tensor_type, 1, 1);
    write_bytes_field(&mut tensor_type, 2, &shape);

    let mut type_proto = Vec::new();
    write_bytes_field(&mut type_proto, 1, &tensor_type);

    let mut vi = Vec::new();
    write_str_field(&mut vi, 1, name);
    write_bytes_field(&mut vi, 2, &type_proto);
    vi
}

fn write_varint(buf: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        buf.push(((v as u8) & 0x7f) | 0x80);
        v >>= 7;
    }
    buf.push(v as u8);
}

fn write_varint_field(buf: &mut Vec<u8>, field: u32, v: u64) {
    write_varint(buf, ((field as u64) << 3) | 0);
    write_varint(buf, v);
}

fn write_bytes_field(buf: &mut Vec<u8>, field: u32, bytes: &[u8]) {
    write_varint(buf, ((field as u64) << 3) | 2);
    write_varint(buf, bytes.len() as u64);
    buf.extend_from_slice(bytes);
}

fn write_str_field(buf: &mut Vec<u8>, field: u32, s: &str) {
    write_bytes_field(buf, field, s.as_bytes());
}
