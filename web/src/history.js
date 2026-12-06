// F11: Geri al / İleri al (undo / redo) yöneticisi
// Her araç değişiminde push(), geri al için undo(), ileri al için redo() çağrılır.

const MAX = 50
const COALESCE_MS = 400

export class HistoryManager {
  constructor() {
    this._stack = []  // [ { name, oldVal, newVal, time } ]
    this._redo  = []  // geri alınan adımlar
  }

  push(name, oldVal, newVal) {
    if (oldVal === newVal) return
    this._redo = []
    const now = Date.now()
    const last = this._stack[this._stack.length - 1]
    // Aynı slider'ın drag sırasında ürettiği birçok küçük adımı tek entry'de birleştir.
    if (last && last.name === name && now - last.time < COALESCE_MS) {
      last.newVal = newVal
      last.time = now
      if (last.oldVal === newVal) this._stack.pop()
      return
    }
    this._stack.push({ name, oldVal, newVal, time: now })
    if (this._stack.length > MAX) this._stack.shift()
  }

  /** Son değişikliği geri alır. { name, val } döner, yoksa null. */
  undo() {
    const entry = this._stack.pop()
    if (!entry) return null
    this._redo.push(entry)
    return { name: entry.name, val: entry.oldVal }
  }

  /** Geri alınan değişikliği yeniden uygular. { name, val } döner, yoksa null. */
  redo() {
    const entry = this._redo.pop()
    if (!entry) return null
    this._stack.push({ ...entry, time: 0 })
    if (this._stack.length > MAX) this._stack.shift()
    return { name: entry.name, val: entry.newVal }
  }

  canUndo() { return this._stack.length > 0 }
  canRedo() { return this._redo.length > 0 }
  clear()   { this._stack = []; this._redo = [] }
}
