package io.livekit.plugin

import kotlin.math.max
import kotlin.math.min

/**
 * Pixel maths for the camera filters (Easybis, 16-12-2026): background blur and black and white.
 * Plain arrays only, so it is unit-tested without Android or WebRTC.
 *
 * Planes are I420: one luma plane (w x h) and two chroma planes ((w+1)/2 x (h+1)/2), one byte per sample.
 */
internal object CameraFilterMath {

  /** Box-blur a plane after shrinking it by [factor]; returns the small blurred plane (sw x sh). */
  fun shrinkBlur(src: ByteArray, w: Int, h: Int, stride: Int, factor: Int, passes: Int = 2): Triple<IntArray, Int, Int> {
    val sw = max(1, w / factor)
    val sh = max(1, h / factor)
    var small = IntArray(sw * sh)
    for (sy in 0 until sh) {
      for (sx in 0 until sw) {
        var sum = 0
        var n = 0
        val y0 = sy * factor
        val x0 = sx * factor
        for (y in y0 until min(h, y0 + factor)) {
          val row = y * stride
          for (x in x0 until min(w, x0 + factor)) {
            sum += src[row + x].toInt() and 0xFF
            n++
          }
        }
        small[sy * sw + sx] = if (n == 0) 0 else sum / n
      }
    }
    repeat(passes) { small = box3(small, sw, sh) }
    return Triple(small, sw, sh)
  }

  private fun box3(p: IntArray, w: Int, h: Int): IntArray {
    val out = IntArray(p.size)
    for (y in 0 until h) {
      for (x in 0 until w) {
        var sum = 0
        var n = 0
        for (dy in -1..1) {
          val yy = y + dy
          if (yy < 0 || yy >= h) continue
          for (dx in -1..1) {
            val xx = x + dx
            if (xx < 0 || xx >= w) continue
            sum += p[yy * w + xx]
            n++
          }
        }
        out[y * w + x] = sum / n
      }
    }
    return out
  }

  /** Bilinear sample of a small plane at the full-size position (x, y). */
  fun sample(small: IntArray, sw: Int, sh: Int, x: Int, y: Int, w: Int, h: Int): Int {
    val fx = ((x + 0.5f) * sw / w - 0.5f).coerceIn(0f, (sw - 1).toFloat())
    val fy = ((y + 0.5f) * sh / h - 0.5f).coerceIn(0f, (sh - 1).toFloat())
    val x0 = fx.toInt()
    val y0 = fy.toInt()
    val x1 = min(sw - 1, x0 + 1)
    val y1 = min(sh - 1, y0 + 1)
    val ax = fx - x0
    val ay = fy - y0
    val top = small[y0 * sw + x0] * (1 - ax) + small[y0 * sw + x1] * ax
    val bot = small[y1 * sw + x0] * (1 - ax) + small[y1 * sw + x1] * ax
    return (top * (1 - ay) + bot * ay + 0.5f).toInt()
  }

  /**
   * The person-ness (0..1) of frame pixel (x, y), read from a mask that the segmenter made for the UPRIGHT
   * picture. [rotation] is the frame's rotation in degrees (0, 90, 180, 270): the frame is shown turned that
   * many degrees clockwise. The mask is mw x mh in upright coordinates.
   */
  fun maskAt(mask: FloatArray, mw: Int, mh: Int, x: Int, y: Int, w: Int, h: Int, rotation: Int): Float {
    // frame pixel -> upright pixel (normalised 0..1)
    val u: Float
    val v: Float
    val nx = (x + 0.5f) / w
    val ny = (y + 0.5f) / h
    when (rotation) {
      90 -> { u = 1f - ny; v = nx }
      180 -> { u = 1f - nx; v = 1f - ny }
      270 -> { u = ny; v = 1f - nx }
      else -> { u = nx; v = ny }
    }
    val mx = min(mw - 1, max(0, (u * mw).toInt()))
    val my = min(mh - 1, max(0, (v * mh).toInt()))
    return mask[my * mw + mx]
  }

  /** Mixes a person pixel and a blurred pixel by the mask: 1 keeps the person, 0 takes the blur. */
  fun mix(orig: Int, blur: Int, person: Float): Int {
    // sharpen the soft edge a little so the outline does not glow
    val a = ((person - 0.25f) / 0.5f).coerceIn(0f, 1f)
    return (orig * a + blur * (1 - a) + 0.5f).toInt().coerceIn(0, 255)
  }

  /** Black and white: neutral chroma. */
  const val GREY: Byte = 128.toByte()
}
