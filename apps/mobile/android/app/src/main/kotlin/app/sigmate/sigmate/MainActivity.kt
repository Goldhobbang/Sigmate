package app.sigmate.sigmate

import android.graphics.Bitmap
import android.media.MediaMetadataRetriever
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel
import java.io.ByteArrayOutputStream
import java.util.concurrent.Executors

class MainActivity : FlutterActivity() {
    private val videoExecutor = Executors.newSingleThreadExecutor()
    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, "sigmate/video_frames")
            .setMethodCallHandler { call, result ->
                if (call.method != "frame") {
                    result.notImplemented()
                    return@setMethodCallHandler
                }
                val path = call.argument<String>("path")
                val ms = call.argument<Number>("ms")?.toLong() ?: 0L
                if (path == null || ms < 0) {
                    result.error("input", "Invalid video path/time", null)
                    return@setMethodCallHandler
                }
                videoExecutor.execute {
                    val retriever = MediaMetadataRetriever()
                    try {
                        retriever.setDataSource(path)
                        val duration = retriever.extractMetadata(
                            MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLong() ?: 0L
                        if (ms >= duration) {
                            runOnUiThread { result.success(null) }
                        } else {
                            val frame = retriever.getFrameAtTime(ms * 1000,
                                MediaMetadataRetriever.OPTION_CLOSEST)
                                ?: throw IllegalStateException("No decoded frame")
                            // Android's retriever JNI applies video rotation metadata
                            // before returning this Bitmap. Do not rotate it a second time.
                            val bytes = ByteArrayOutputStream()
                            frame.compress(Bitmap.CompressFormat.JPEG, 85, bytes)
                            val data = mapOf("bytes" to bytes.toByteArray(),
                                "width" to frame.width, "height" to frame.height,
                                "duration_ms" to duration)
                            frame.recycle()
                            runOnUiThread { result.success(data) }
                        }
                    } catch (e: Exception) {
                        runOnUiThread { result.error("video", e.message, null) }
                    } finally {
                        retriever.release()
                    }
                }
            }
    }
    override fun onDestroy() {
        videoExecutor.shutdown()
        super.onDestroy()
    }
}
