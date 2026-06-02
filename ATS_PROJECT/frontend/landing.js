/* Landing page — theme + scroll animations */
const html = document.documentElement;
const themeBtn = document.getElementById("themeToggle");

const savedTheme = localStorage.getItem("ats-theme") || "light";
html.setAttribute("data-theme", savedTheme);
if (themeBtn) themeBtn.textContent = savedTheme === "dark" ? "☀" : "☾";

themeBtn?.addEventListener("click", () => {
  const next = html.getAttribute("data-theme") === "dark" ? "light" : "dark";
  html.setAttribute("data-theme", next);
  localStorage.setItem("ats-theme", next);
  themeBtn.textContent = next === "dark" ? "☀" : "☾";
});

/* Scroll reveal */
const revealEls = document.querySelectorAll(".reveal");
const observer = new IntersectionObserver(
  (entries) => {
    entries.forEach((e) => {
      if (e.isIntersecting) e.target.classList.add("visible");
    });
  },
  { threshold: 0.12, rootMargin: "0px 0px -40px 0px" }
);
revealEls.forEach((el) => observer.observe(el));

/* Animate stat counters */
function animateCount(el, target) {
  const duration = 1200;
  const start = performance.now();
  const run = (now) => {
    const t = Math.min((now - start) / duration, 1);
    const eased = 1 - Math.pow(1 - t, 3);
    el.textContent = Math.round(target * eased);
    if (t < 1) requestAnimationFrame(run);
  };
  requestAnimationFrame(run);
}

const statsObserver = new IntersectionObserver(
  (entries) => {
    entries.forEach((e) => {
      if (!e.isIntersecting) return;
      const el = e.target;
      const target = parseInt(el.dataset.count, 10);
      if (!isNaN(target)) animateCount(el, target);
      statsObserver.unobserve(el);
    });
  },
  { threshold: 0.5 }
);

document.querySelectorAll("[data-count]").forEach((el) => statsObserver.observe(el));

/* Header shadow on scroll */
const header = document.querySelector(".lp-header");
window.addEventListener("scroll", () => {
  if (!header) return;
  header.style.boxShadow = window.scrollY > 20
    ? "0 4px 24px rgba(0,0,0,0.08)"
    : "none";
});
