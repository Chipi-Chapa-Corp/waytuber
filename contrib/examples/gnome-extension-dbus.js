// Minimal GNOME Shell Extension D-Bus client for Waytuber (GJS / GNOME 46+)
import Gio from 'gi://Gio';

const WAYTUBER_XML = `
<node>
  <interface name="io.github.waytuber.Daemon">
    <method name="GetStatus"><arg type="s" direction="out" name="json"/></method>
    <method name="ListModels"><arg type="s" direction="out" name="json"/></method>
    <method name="LoadModel"><arg type="s" direction="in" name="spec"/><arg type="s" direction="out" name="json"/></method>
    <method name="PickModel"><arg type="s" direction="out" name="json"/></method>
    <method name="ToggleCamera"><arg type="s" direction="out" name="json"/></method>
    <method name="SetExpression">
      <arg type="s" direction="in" name="name"/>
      <arg type="d" direction="in" name="weight"/>
      <arg type="b" direction="in" name="exclusive"/>
      <arg type="s" direction="out" name="json"/>
    </method>
    <method name="CycleExpression"><arg type="s" direction="out" name="json"/></method>
    <property name="CameraEnabled" type="b" access="read"/>
    <property name="CameraStreaming" type="b" access="read"/>
    <property name="ActiveModelId" type="s" access="read"/>
    <property name="ActiveExpression" type="s" access="read"/>
    <property name="PipewireNodeId" type="u" access="read"/>
    <signal name="Event"><arg type="s" name="event_json"/></signal>
  </interface>
</node>`;

const WaytuberProxy = Gio.DBusProxy.makeProxyWrapper(WAYTUBER_XML);

export function createWaytuberProxy(onEvent) {
    const proxy = new WaytuberProxy(
        Gio.DBus.session,
        'io.github.waytuber.Daemon',
        '/io/github/waytuber/Daemon',
    );
    proxy.connectSignal('Event', (_p, _sender, [json]) => {
        onEvent(JSON.parse(json));
    });
    return proxy;
}
