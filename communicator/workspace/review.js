// Confirm exactly the local action being previewed, or discard it.
export function createReview(dialog, draft) {
  const title = dialog.querySelector('#review-title')
  const text = dialog.querySelector('#review-text')
  const confirm = dialog.querySelector('#confirm')
  let pending = null

  function clear() {
    pending = null
    text.textContent = ''
  }

  dialog.addEventListener('close', clear)
  confirm.onclick = () => {
    const request = pending
    clear()
    dialog.close()
    if (request && draft.revision === request.revision) request.apply()
  }

  return {
    open(heading, literal, action, apply) {
      if (dialog.open) return
      title.textContent = heading
      text.textContent = literal
      confirm.textContent = action
      pending = {revision: draft.revision, apply}
      dialog.showModal()
    },
    cancel() {
      clear()
      if (dialog.open) dialog.close()
    }
  }
}
