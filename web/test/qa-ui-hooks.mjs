// Resolves the browser's absolute "/engine/..." imports to web/engine so client view code loads in node.
export async function resolve(spec, ctx, next) {
  if (spec.startsWith("/engine/")) return next(new URL(`../${spec.slice(1)}`, import.meta.url).href, ctx);
  return next(spec, ctx);
}
