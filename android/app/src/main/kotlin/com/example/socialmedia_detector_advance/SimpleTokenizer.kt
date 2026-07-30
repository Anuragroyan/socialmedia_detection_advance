package com.example.socialmedia_detector_advance

import android.content.Context
import java.io.BufferedReader
import java.io.InputStreamReader

class SimpleTokenizer(private val context: Context) {

    private val vocab: Map<String, Int>
    private val unkToken = "[UNK]"
    private val padToken = "[PAD]"
    private val clsToken = "[CLS]"
    private val sepToken = "[SEP]"
    private val maxLength = 32
    private val maxInputCharsPerWord = 100

    init {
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

    // ==== Basic tokenization: lowercase + split off punctuation ====
    private fun isPunctuation(c: Char): Boolean {
        val code = c.code
        return (code in 33..47) || (code in 58..64) || (code in 91..96) || (code in 123..126)
    }

    private fun basicTokenize(text: String): List<String> {
        val cleaned = text.lowercase().trim()
        val tokens = mutableListOf<String>()
        val sb = StringBuilder()

        fun flush() {
            if (sb.isNotEmpty()) {
                tokens.add(sb.toString())
                sb.clear()
            }
        }

        for (c in cleaned) {
            if (c.isWhitespace()) {
                flush()
            } else if (isPunctuation(c)) {
                flush()
                tokens.add(c.toString())
            } else {
                sb.append(c)
            }
        }
        flush()
        return tokens
    }

    // ==== WordPiece tokenization ====
    // Greedy longest-match-first against vocab.txt, using "##" prefix for
    // subword continuations — matches DistilBERT's actual tokenizer.
    private fun wordpieceTokenize(word: String): List<String> {
        if (word.length > maxInputCharsPerWord) return listOf(unkToken)

        val subTokens = mutableListOf<String>()
        var start = 0
        var isBad = false

        while (start < word.length) {
            var end = word.length
            var curSubstr: String? = null
            while (start < end) {
                var substr = word.substring(start, end)
                if (start > 0) substr = "##$substr"
                if (vocab.containsKey(substr)) {
                    curSubstr = substr
                    break
                }
                end -= 1
            }
            if (curSubstr == null) {
                isBad = true
                break
            }
            subTokens.add(curSubstr)
            start = end
        }

        return if (isBad) listOf(unkToken) else subTokens
    }

    fun tokenize(text: String): List<String> {
        val basicTokens = basicTokenize(text)
        val wordpieceTokens = mutableListOf<String>()
        for (token in basicTokens) {
            wordpieceTokens.addAll(wordpieceTokenize(token))
        }
        return wordpieceTokens
    }

    // Adds [CLS] at the start and [SEP] before padding, matching what
    // Hugging Face's tokenizer() does by default during training.
    fun convertTokensToIds(tokens: List<String>): LongArray {
        val clsId = vocab[clsToken] ?: 0
        val sepId = vocab[sepToken] ?: 0
        val unkId = vocab[unkToken] ?: 0
        val padId = vocab[padToken] ?: 0

        val ids = mutableListOf<Int>()
        ids.add(clsId)

        val truncated = tokens.take(maxLength - 2) // room for [CLS] and [SEP]
        for (token in truncated) {
            ids.add(vocab[token] ?: unkId)
        }
        ids.add(sepId)

        while (ids.size < maxLength) {
            ids.add(padId)
        }

        return ids.take(maxLength).map { it.toLong() }.toLongArray()
    }

    fun getAttentionMask(inputIds: LongArray): LongArray {
        val padId = vocab[padToken]?.toLong() ?: 0L
        return inputIds.map { if (it != padId) 1L else 0L }.toLongArray()
    }
}


//package com.example.socialmedia_detector_advance
//
//import android.content.Context
//import java.io.BufferedReader
//import java.io.InputStreamReader
//
//class SimpleTokenizer(private val context: Context) {
//
//    private val vocab: Map<String, Int>
//    private val unkToken = "[UNK]"
//    private val padToken = "[PAD]"
//    private val maxLength = 32
//
//    init {
//        // ✅ Correct: access assets from context
//        val inputStream = context.assets.open("tokenizer/vocab.txt")
//        val reader = BufferedReader(InputStreamReader(inputStream))
//        val map = mutableMapOf<String, Int>()
//        var index = 0
//        reader.forEachLine { line ->
//            map[line.trim()] = index++
//        }
//        reader.close()
//        vocab = map
//    }
//
//    fun tokenize(text: String): List<String> {
//        return text.lowercase()
//            .replace(Regex("[^a-z0-9 ]"), "") // Remove punctuation
//            .split(" ")
//            .filter { it.isNotEmpty() }
//    }
//
//    fun convertTokensToIds(tokens: List<String>): LongArray {
//        val ids = tokens.map { token ->
//            vocab[token] ?: vocab[unkToken] ?: 0 // fallback to [UNK] or index 0
//        }.toMutableList()
//
//        while (ids.size < maxLength) {
//            ids.add(vocab[padToken] ?: 0)
//        }
//
//        return ids.take(maxLength).map { it.toLong() }.toLongArray()
//    }
//
//    fun getAttentionMask(inputIds: LongArray): LongArray {
//        val padId = vocab[padToken]?.toLong() ?: 0L
//        return inputIds.map { if (it != padId) 1L else 0L }.toLongArray()
//    }
//}
