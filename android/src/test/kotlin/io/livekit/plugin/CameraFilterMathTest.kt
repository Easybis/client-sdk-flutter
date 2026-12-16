package io.livekit.plugin

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class CameraFilterMathTest {

  @Test
  fun `a flat plane stays flat after shrink and blur`() {
    val w = 64
    val h = 36
    val src = ByteArray(w * h) { 77 }
    val (small, sw, sh) = CameraFilterMath.shrinkBlur(src, w, h, w, 8)
    assertEquals(8, sw)
    assertEquals(4, sh)
    assertTrue(small.all { it == 77 })
    assertEquals(77, CameraFilterMath.sample(small, sw, sh, 10, 10, w, h))
  }

  @Test
  fun `blur softens a hard edge`() {
    val w = 64
    val h = 8
    // left half black, right half white
    val src = ByteArray(w * h) { i -> if (i % w < w / 2) 0 else 255.toByte() }
    val (small, sw, sh) = CameraFilterMath.shrinkBlur(src, w, h, w, 4)
    val atEdge = CameraFilterMath.sample(small, sw, sh, w / 2, 4, w, h)
    assertTrue(atEdge in 60..195, "edge should be grey, was $atEdge")
    assertEquals(0, CameraFilterMath.sample(small, sw, sh, 0, 4, w, h))
    assertEquals(255, CameraFilterMath.sample(small, sw, sh, w - 1, 4, w, h))
  }

  @Test
  fun `mix keeps the person and takes the blur for the background`() {
    assertEquals(200, CameraFilterMath.mix(200, 50, 1f))
    assertEquals(50, CameraFilterMath.mix(200, 50, 0f))
    assertEquals(125, CameraFilterMath.mix(200, 50, 0.5f))
  }

  // An upright 2x1 mask: person on the LEFT half of the upright picture.
  private val leftPerson = floatArrayOf(1f, 0f)

  @Test
  fun `mask without rotation maps straight`() {
    val w = 100
    val h = 50
    assertEquals(1f, CameraFilterMath.maskAt(leftPerson, 2, 1, 10, 25, w, h, 0))
    assertEquals(0f, CameraFilterMath.maskAt(leftPerson, 2, 1, 90, 25, w, h, 0))
  }

  @Test
  fun `mask for a frame shown turned 90 degrees`() {
    // Frame 50 wide x 100 high, shown turned 90 clockwise -> upright is 100 x 50.
    // Upright left half = frame BOTTOM half (the frame's bottom edge becomes the upright left edge).
    val w = 50
    val h = 100
    assertEquals(1f, CameraFilterMath.maskAt(leftPerson, 2, 1, 25, 90, w, h, 90))
    assertEquals(0f, CameraFilterMath.maskAt(leftPerson, 2, 1, 25, 10, w, h, 90))
  }

  @Test
  fun `mask for a frame shown turned 270 degrees (front camera held upright)`() {
    // Turned 270 clockwise: the frame's TOP edge becomes the upright left edge.
    val w = 50
    val h = 100
    assertEquals(1f, CameraFilterMath.maskAt(leftPerson, 2, 1, 25, 10, w, h, 270))
    assertEquals(0f, CameraFilterMath.maskAt(leftPerson, 2, 1, 25, 90, w, h, 270))
  }

  @Test
  fun `mask for a frame shown upside down`() {
    val w = 100
    val h = 50
    assertEquals(0f, CameraFilterMath.maskAt(leftPerson, 2, 1, 10, 25, w, h, 180))
    assertEquals(1f, CameraFilterMath.maskAt(leftPerson, 2, 1, 90, 25, w, h, 180))
  }
}
