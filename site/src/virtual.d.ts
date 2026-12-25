// starlight-pydocs exposes its validated configuration as a Vite virtual
// module for its own routes; src/pages/og/ imports it to render an Open Graph
// image for every generated API page. The plugin ships no declaration for it.
declare module 'virtual:starlight-pydocs/context' {
  const context: Parameters<typeof import('starlight-pydocs/pages').listPydocsPages>[0];
  export default context;
}
