import { useEffect, useRef } from 'react'

/**
 * Repeatedly call `fn` every `delay` milliseconds while `active` is true.
 *
 * The callback is kept in a ref so that changing it does not restart the
 * interval. `fn` should return a promise; errors are handled by the caller.
 */
export default function usePolling(fn, delay = 1500, active = true) {
  const saved = useRef(fn)

  useEffect(() => {
    saved.current = fn
  }, [fn])

  useEffect(() => {
    if (!active) return undefined
    let cancelled = false
    const tick = async () => {
      if (cancelled) return
      try {
        await saved.current()
      } catch {
        /* the caller decides how to surface errors */
      }
    }
    const id = setInterval(tick, delay)
    tick()
    return () => {
      cancelled = true
      clearInterval(id)
    }
  }, [delay, active])
}
