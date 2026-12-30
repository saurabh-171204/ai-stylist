const CACHE = "stylist-v1";
self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(["/app", "/manifest.json"])));
});
self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  if (url.pathname === "/app" || url.pathname === "/manifest.json") {
    e.respondWith(caches.match(e.request).then((r) => r || fetch(e.request)));
  }
});