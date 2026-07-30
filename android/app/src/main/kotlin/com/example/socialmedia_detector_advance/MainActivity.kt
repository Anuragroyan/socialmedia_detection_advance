package com.example.socialmedia_detector_advance

import android.content.Context
import android.util.Log
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel
import ai.onnxruntime.*
import java.io.File

class MainActivity : FlutterActivity() {

    private val CHANNEL = "platform_detector"
    private lateinit var ortEnvironment: OrtEnvironment
    private lateinit var ortSession: OrtSession
    private val labels = listOf("facebook", "instagram", "messenger", "twitter", "whatsapp")

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)

        try {
            val modelFile = loadOnnxModel(this)
            ortEnvironment = OrtEnvironment.getEnvironment()
            ortSession = ortEnvironment.createSession(modelFile.absolutePath)
        } catch (e: Exception) {
            Log.e("ONNX", "Failed to load model", e)
            return
        }

        MethodChannel(flutterEngine.dartExecutor.binaryMessenger, CHANNEL).setMethodCallHandler { call, result ->
            if (call.method == "predictPlatform") {
                val inputIds = call.argument<List<Int>>("input_ids") ?: emptyList()
                val attentionMask = call.argument<List<Int>>("attention_mask") ?: emptyList()

                if (inputIds.size != 32 || attentionMask.size != 32) {
                    result.error("INVALID_INPUT", "Input arrays must be length 32", null)
                    return@setMethodCallHandler
                }

                try {
                    val prediction = predict(inputIds, attentionMask)
                    result.success(prediction)
                } catch (e: Exception) {
                    Log.e("ONNX", "Prediction failed", e)
                    result.error("PREDICTION_FAILED", e.message, null)
                }
            } else {
                result.notImplemented()
            }
        }
    }

    private fun loadOnnxModel(context: Context): File {
        val fileName = "platform_classifier.onnx"
        val assetPath = "model/$fileName"
        val file = File(context.cacheDir, fileName)
        if (!file.exists()) {
            context.assets.open(assetPath).use { input ->
                file.outputStream().use { output -> input.copyTo(output) }
            }
        }
        return file
    }

    private fun predict(inputIds: List<Int>, attentionMask: List<Int>): String {
        val inputIdArray = LongArray(32) { idx -> inputIds.getOrElse(idx) { 0 }.toLong() }
        val attentionArray = LongArray(32) { idx -> attentionMask.getOrElse(idx) { 0 }.toLong() }

        val inputTensor = OnnxTensor.createTensor(ortEnvironment, inputIdArray.reshape(1, 32))
        val attentionTensor = OnnxTensor.createTensor(ortEnvironment, attentionArray.reshape(1, 32))
        val inputs = mapOf("input_ids" to inputTensor, "attention_mask" to attentionTensor)

        // NOTE: do NOT wrap ortSession in .use { } here — that closes the
        // session after this single call, which breaks every prediction
        // after the first one. The session is created once in
        // configureFlutterEngine() and should live for the app's lifetime.
        // Only close the per-call tensors/output below.
        val output = ortSession.run(inputs)
        try {
            val logits = (output[0].value as Array<FloatArray>)[0]
            val predictedIndex = logits.indices.maxByOrNull { i -> logits[i] } ?: 0
            return labels[predictedIndex]
        } finally {
            inputTensor.close()
            attentionTensor.close()
            output.close()
        }
    }

    private fun LongArray.reshape(rows: Int, cols: Int): Array<LongArray> {
        require(this.size == rows * cols) { "Invalid shape" }
        return Array(rows) { r -> LongArray(cols) { c -> this[r * cols + c] } }
    }

    override fun onDestroy() {
        super.onDestroy()
        if (::ortSession.isInitialized) ortSession.close()
        if (::ortEnvironment.isInitialized) ortEnvironment.close()
    }
}