package io.livekit.plugin

import android.util.Log
import com.cloudwebrtc.webrtc.video.LocalVideoTrack
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.segmentation.Segmentation
import com.google.mlkit.vision.segmentation.Segmenter
import com.google.mlkit.vision.segmentation.selfie.SelfieSegmenterOptions
import org.webrtc.JavaI420Buffer
import org.webrtc.VideoFrame
import java.nio.ByteBuffer
import java.util.concurrent.TimeUnit
import kotlin.math.abs
import kotlin.math.max

/**
 * Camera filters on the outgoing camera (Easybis, 16-12-2026):
 *  - background blur: Google ML Kit selfie segmentation finds the person on the phone itself; everything else is
 *    blurred. Sent at up to 640 px on the long side while it is on (the maths runs on the CPU).
 *  - black and white: colour dropped, for weak networks.
 * Any error leaves the frame as it was: a filter must never stop the camera or close the app.
 */
internal class CameraFilterProcessor : LocalVideoTrack.ExternalVideoFrameProcessing {
  @Volatile var blur = false
  @Volatile var mono = false

  private var segmenter: Segmenter? = null
  private var mask: FloatArray? = null
  private var maskW = 0
  private var maskH = 0
  private var maskUnrotated = false
  private var frameNo = 0L
  private var failures = 0

  override fun onFrame(frame: VideoFrame): VideoFrame {
    if (!blur && !mono) return frame
    return try {
      filter(frame)
    } catch (t: Throwable) {
      if (failures++ < 5) Log.w(TAG, "camera filter skipped a frame", t)
      frame
    }
  }

  fun close() {
    try {
      segmenter?.close()
    } catch (_: Throwable) {
    }
    segmenter = null
    mask = null
  }

  private fun filter(frame: VideoFrame): VideoFrame {
    val src = frame.buffer
    val doBlur = blur
    val (ow, oh) = if (doBlur) fit(src.width, src.height, OUT_LONG) else Pair(src.width, src.height)
    val scaled = if (ow != src.width || oh != src.height) src.cropAndScale(0, 0, src.width, src.height, ow, oh) else null
    val i420 = (scaled ?: src).toI420() ?: run { scaled?.release(); return frame }
    try {
      val w = i420.width
      val h = i420.height
      val cw = (w + 1) / 2
      val ch = (h + 1) / 2
      val y = plane(i420.dataY, i420.strideY, w, h)
      val u = plane(i420.dataU, i420.strideU, cw, ch)
      val v = plane(i420.dataV, i420.strideV, cw, ch)

      if (doBlur) {
        if (frameNo++ % 2 == 0L) segment(src, frame.rotation)
        blurBackground(y, w, h, frame.rotation, 1)
        if (!mono) {
          blurBackground(u, cw, ch, frame.rotation, 2)
          blurBackground(v, cw, ch, frame.rotation, 2)
        }
      }
      if (mono) {
        u.fill(CameraFilterMath.GREY)
        v.fill(CameraFilterMath.GREY)
      }

      val out = JavaI420Buffer.allocate(w, h)
      put(out.dataY, out.strideY, y, w, h)
      put(out.dataU, out.strideU, u, cw, ch)
      put(out.dataV, out.strideV, v, cw, ch)
      return VideoFrame(out, frame.rotation, frame.timestampNs)
    } finally {
      i420.release()
      scaled?.release()
    }
  }

  /** Blurs every sample whose place the mask calls background. [sub] = 2 for the half-size chroma planes. */
  private fun blurBackground(p: ByteArray, w: Int, h: Int, rotation: Int, sub: Int) {
    val (small, sw, sh) = CameraFilterMath.shrinkBlur(p, w, h, w, BLUR_SHRINK / sub)
    val m = mask
    val rot = if (maskUnrotated) 0 else rotation
    for (yy in 0 until h) {
      val row = yy * w
      for (xx in 0 until w) {
        val person = if (m == null) 0f else CameraFilterMath.maskAt(m, maskW, maskH, xx, yy, w, h, rot)
        if (person >= 0.75f) continue
        val orig = p[row + xx].toInt() and 0xFF
        val b = CameraFilterMath.sample(small, sw, sh, xx, yy, w, h)
        p[row + xx] = CameraFilterMath.mix(orig, b, person).toByte()
      }
    }
  }

  /** Runs the segmenter on a small copy of the frame and keeps the newest mask. */
  private fun segment(src: VideoFrame.Buffer, rotation: Int) {
    val seg = segmenter ?: Segmentation.getClient(
      SelfieSegmenterOptions.Builder().setDetectorMode(SelfieSegmenterOptions.STREAM_MODE).build(),
    ).also { segmenter = it }
    val (sw, sh) = fit(src.width, src.height, SEG_LONG)
    val small = src.cropAndScale(0, 0, src.width, src.height, sw, sh)
    val i = small.toI420()
    try {
      if (i == null) return
      val nv21 = toNv21(i)
      val img = InputImage.fromByteArray(nv21, i.width, i.height, rotation, InputImage.IMAGE_FORMAT_NV21)
      val r = Tasks.await(seg.process(img), 300, TimeUnit.MILLISECONDS)
      val buf = r.buffer.duplicate().order(java.nio.ByteOrder.nativeOrder())
      buf.rewind()
      val out = FloatArray(r.width * r.height)
      buf.asFloatBuffer().get(out)
      mask = out
      maskW = r.width
      maskH = r.height
      // ML Kit gives the mask for the upright picture; if it ever comes back in the frame's own shape, read it so
      maskUnrotated = (rotation == 90 || rotation == 270) &&
        abs(r.width.toFloat() / r.height - i.width.toFloat() / i.height) < 0.05f
    } finally {
      i?.release()
      small.release()
    }
  }

  private fun toNv21(i: VideoFrame.I420Buffer): ByteArray {
    val w = i.width
    val h = i.height
    val cw = (w + 1) / 2
    val ch = (h + 1) / 2
    val out = ByteArray(w * h + 2 * cw * ch)
    val y = plane(i.dataY, i.strideY, w, h)
    System.arraycopy(y, 0, out, 0, w * h)
    val u = plane(i.dataU, i.strideU, cw, ch)
    val v = plane(i.dataV, i.strideV, cw, ch)
    var o = w * h
    for (k in 0 until cw * ch) {
      out[o++] = v[k]
      out[o++] = u[k]
    }
    return out
  }

  companion object {
    private const val TAG = "CameraFilter"
    private const val OUT_LONG = 640 // sent size while blurring (long side)
    private const val SEG_LONG = 256 // size the segmenter looks at
    private const val BLUR_SHRINK = 8 // background blur strength (luma)

    fun fit(w: Int, h: Int, long: Int): Pair<Int, Int> {
      val l = max(w, h)
      if (l <= long) return Pair(w and 1.inv(), h and 1.inv())
      val s = long.toFloat() / l
      return Pair(((w * s).toInt()) and 1.inv(), ((h * s).toInt()) and 1.inv())
    }

    private fun plane(b: ByteBuffer, stride: Int, w: Int, h: Int): ByteArray {
      val out = ByteArray(w * h)
      val d = b.duplicate()
      for (r in 0 until h) {
        d.position(r * stride)
        d.get(out, r * w, w)
      }
      return out
    }

    private fun put(b: ByteBuffer, stride: Int, src: ByteArray, w: Int, h: Int) {
      val d = b.duplicate()
      for (r in 0 until h) {
        d.position(r * stride)
        d.put(src, r * w, w)
      }
    }
  }
}
