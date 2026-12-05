// F11: Geri al (undo) yöneticisi
// Her araç değişiminde push(), geri al için undo() çağrılır.

const MAX = 50

export class HistoryManager {
  constructor() {
    this._stack = []  // [ { name, oldVal, newVal } ]
  }

  push(name, oldVal, newVal) {
    if (oldVal === newVal) return
    this._stack.push({ name, oldVal, newVal })
    if (this._stack.length > MAX) this._stack.shift()
  }

  /** Son değişikliği geri alır. { name, val } döner, yoksa null. */
  undo() {
    const entry = this._stack.pop()
    if (!entry) return null
    return { name: entry.name, val: entry.oldVal }
  }

  canUndo() { return this._stack.length > 0 }
  clear()   { this._stack = [] }
}
