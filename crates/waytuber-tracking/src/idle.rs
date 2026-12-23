pub struct IdleAnimator {
    time: f32,
    next_blink_at: f32,
    blink_elapsed: f32,
    blinking: bool,
    rng_state: u32,
}

pub struct IdleSample {
    pub head_yaw: f32,
    pub head_pitch: f32,
    pub head_roll: f32,
    pub gaze_x: f32,
    pub gaze_y: f32,
    pub blink: f32,
    pub breath: f32,
    pub body_sway: f32,
}

impl IdleAnimator {
    pub fn new() -> Self {
        Self {
            time: 0.0,
            next_blink_at: 2.6,
            blink_elapsed: 0.0,
            blinking: false,
            rng_state: 0x5EED_CAFE,
        }
    }

    fn next_unit(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng_state = x;
        (x as f32) / (u32::MAX as f32)
    }

    pub fn step(&mut self, dt: f32) -> IdleSample {
        self.time += dt;
        let t = self.time;

        let blink = if self.blinking {
            self.blink_elapsed += dt;
            let dur = 0.15;
            if self.blink_elapsed >= dur {
                self.blinking = false;
                self.blink_elapsed = 0.0;
                self.next_blink_at = t + 2.4 + self.next_unit() * 3.4;
                0.0
            } else {
                let p = self.blink_elapsed / dur;
                (p * std::f32::consts::PI).sin()
            }
        } else {
            if t >= self.next_blink_at {
                self.blinking = true;
                self.blink_elapsed = 0.0;
            }
            0.0
        };

        IdleSample {
            head_yaw: (t * 0.65).sin() * 0.065 + (t * 0.27).cos() * 0.035,
            head_pitch: (t * 0.48).sin() * 0.04,
            head_roll: (t * 0.55).sin() * 0.045,
            gaze_x: (t * 0.41).sin() * 0.18,
            gaze_y: (t * 0.33).cos() * 0.1,
            blink,
            breath: (t * 1.65).sin() * 0.5 + 0.5,
            body_sway: (t * 0.72).sin(),
        }
    }
}

impl Default for IdleAnimator {
    fn default() -> Self {
        Self::new()
    }
}
