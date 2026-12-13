(function () {
  "use strict";

  const filter = document.querySelector("[data-autosubmit]");
  if (filter) filter.addEventListener("change", () => filter.form.submit());

  const reply = document.getElementById("reply");
  const editButton = document.querySelector("[data-edit]");
  const status = document.getElementById("decision");
  const actions = document.getElementById("actions");

  function save(decision) {
    fetch(actions.dataset.url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        decision: decision,
        reply: reply ? reply.value : "",
        source: actions.dataset.source || null,
      }),
    })
      .then((r) => r.json().then((data) => ({ ok: r.ok, data: data })))
      .then(({ ok, data }) => {
        if (!ok) {
          status.textContent = "Not saved: " + data.error;
          return;
        }
        status.textContent = "Current decision: ";
        const strong = document.createElement("strong");
        strong.textContent = data.decision;
        status.append(strong, " at " + data.decided_at);
        if (reply) reply.readOnly = true;
        if (editButton) editButton.textContent = "Edit";
      })
      .catch(() => { status.textContent = "Not saved: the server did not answer."; });
  }

  document.querySelectorAll("[data-decision]").forEach((button) => {
    button.addEventListener("click", () => save(button.dataset.decision));
  });

  if (editButton && reply) {
    editButton.addEventListener("click", () => {
      if (reply.readOnly) {
        reply.readOnly = false;
        reply.focus();
        editButton.textContent = "Save edit";
      } else {
        save("edited");
      }
    });
  }

  const reset = document.querySelector("[data-reset]");
  if (reset && reply) reset.addEventListener("click", () => { reply.value = reply.dataset.original; });

  const run = document.querySelector("[data-run-live]");
  if (run) {
    run.addEventListener("submit", (event) => {
      if (!confirm("Run the drafter and checker on the Claude API for this ticket? This costs money (about USD 0.05-0.15).")) {
        event.preventDefault();
        return;
      }
      const button = run.querySelector("button");
      button.disabled = true;
      button.textContent = "Running… (up to a minute)";
    });
  }
})();
