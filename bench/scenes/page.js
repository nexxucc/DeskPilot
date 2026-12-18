"use strict";
(() => {
  const run = document.body.dataset.run;
  const mutation = document.body.dataset.mutation;
  let n = 0;
  const report = (type, extra = {}) => {
    const t_ms = performance.timeOrigin + performance.now();
    fetch("/event?run=" + encodeURIComponent(run), {
      method: "POST",
      keepalive: true,
      body: JSON.stringify({ n: n++, type, t_ms, ...extra }),
    });
  };
  const keyOf = (node) => node.closest?.("[data-k]")?.dataset.k ?? null;

  const dismiss = (shade) => {
    shade.remove();
    report("dismissed");
  };

  for (const type of ["click", "dblclick", "contextmenu", "auxclick"]) {
    document.addEventListener(type, (e) => {
      if (e.target.closest("a")) e.preventDefault();
      // A click on a label is followed by a generated one on its checkbox: count the pair once.
      if (type === "click" && e.target.tagName === "INPUT" && e.detail === 0 && e.target.closest("label")) return;
      report(type, { k: keyOf(e.target) });
      if (type !== "click") return;
      const view = e.target.closest("[data-view]")?.dataset.view;
      if (view) document.querySelectorAll("section").forEach((s) => (s.hidden = s.dataset.name !== view));
      if (e.target.closest("[data-close]")) dismiss(e.target.closest(".shade"));
    }, true);
  }
  document.addEventListener("keydown", (e) => {
    const mods = [e.ctrlKey && "ctrl", e.altKey && "alt", e.shiftKey && "shift", e.metaKey && "super"].filter(Boolean);
    report("key", { key: [...mods, e.key].join("+"), k: keyOf(e.target) });
    const shade = document.querySelector(".shade");
    if (e.key === "Escape" && shade?.querySelector("[data-close]")) dismiss(shade);
  }, true);
  document.addEventListener("input", (e) => {
    if (e.target.type !== "checkbox") report("input", { k: keyOf(e.target), value: e.target.value });
  }, true);
  document.addEventListener("change", (e) => {
    if (e.target.type === "checkbox") report("change", { k: keyOf(e.target), checked: e.target.checked });
  }, true);
  document.addEventListener("submit", (e) => {
    e.preventDefault();
    const value = e.target.querySelector("input").value;
    report("submit", { value });
    document.getElementById("out").textContent = "Searching for " + value;
  }, true);

  if (document.querySelector("[data-start=middle]")) scrollTo(0, (document.body.scrollHeight - innerHeight) / 2);
  let lastY = scrollY;
  addEventListener("scroll", () => {
    if (scrollY !== lastY) report("scroll", { dir: scrollY > lastY ? "down" : "up", y: Math.round(scrollY) });
    lastY = scrollY;
  });

  const mutate = () => {
    const template = document.getElementById("swap");
    const node = template.content.cloneNode(true);
    if (mutation === "insert") {
      document.getElementById("slot").append(node);
    } else if (mutation === "swap") {
      document.querySelector("[data-k=the-link]").replaceWith(node);
    } else if (mutation === "cover") {
      document.body.append(node);
      setTimeout(() => {
        document.querySelector(".shade")?.remove();
        report("uncovered");
      }, Number(template.dataset.clearMs));
    }
    report("mutated");
  };
  const source = new EventSource("/control?run=" + encodeURIComponent(run));
  source.addEventListener("mutate", mutate, { once: true });
  source.onopen = () => {
    source.onopen = null;
    report("ready");
  };
})();
