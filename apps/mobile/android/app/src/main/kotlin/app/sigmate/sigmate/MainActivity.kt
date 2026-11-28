package app.sigmate.sigmate

import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel

class MainActivity : FlutterActivity() {
    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        MethodChannel(
            flutterEngine.dartExecutor.binaryMessenger,
            "app.sigmate/device",
        ).setMethodCallHandler { call, result ->
            if (call.method == "supportsPoseAnalysis") {
                val arch = (System.getProperty("os.arch") ?: "").lowercase()
                val supported = arch.contains("aarch64") ||
                    arch.contains("arm64") ||
                    arch.startsWith("arm")
                result.success(supported)
            } else {
                result.notImplemented()
            }
        }
    }
}
