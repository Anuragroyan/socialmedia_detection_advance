package com.example.socialmedia_detector_advance

import android.content.Context
import java.io.BufferedReader
import java.io.InputStreamReader

class SimpleTokenizer(private val context: Context) {

    private val vocab: Map<String, Int>
    private val unkToken = "[UNK]"
    private val padToken = "[PAD]"
    private val maxLength = 32

    init {
        // ✅ Correct: access assets from context
        val inputStream = context.assets.open("tokenizer/vocab.txt")
        val reader = BufferedReader(InputStreamReader(inputStream))
        val map = mutableMapOf<String, Int>()
        var index = 0
        reader.forEachLine { line ->
            map[line.trim()] = index++
        }
        reader.close()
        vocab = map
    }

    fun tokenize(text: String): List<String> {
        return text.lowercase()
            .replace(Regex("[^a-z0-9 ]"), "") // Remove punctuation
            .split(" ")
            .filter { it.isNotEmpty() }
    }

    fun convertTokensToIds(tokens: List<String>): LongArray {
        val ids = tokens.map { token ->
            vocab[token] ?: vocab[unkToken] ?: 0 // fallback to [UNK] or index 0
        }.toMutableList()

        while (ids.size < maxLength) {
            ids.add(vocab[padToken] ?: 0)
        }

        return ids.take(maxLength).map { it.toLong() }.toLongArray()
    }

    fun getAttentionMask(inputIds: LongArray): LongArray {
        val padId = vocab[padToken]?.toLong() ?: 0L
        return inputIds.map { if (it != padId) 1L else 0L }.toLongArray()
    }
}
