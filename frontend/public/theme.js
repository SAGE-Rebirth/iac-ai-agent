// Runs before first paint so a saved theme doesn't flash.
try {
  const saved = localStorage.getItem('theme')
  if (saved === 'light' || saved === 'dark') document.documentElement.dataset.theme = saved
} catch {
  // Storage can be blocked; the system theme still applies.
}
