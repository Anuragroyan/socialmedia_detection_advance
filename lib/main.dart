import 'dart:convert';
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

void main() => runApp(PlatformPredictorApp());

class PlatformPredictorApp extends StatelessWidget {
  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Platform Predictor',
      theme: ThemeData(primarySwatch: Colors.teal),
      home: PlatformHomePage(),
      debugShowCheckedModeBanner: false,
    );
  }
}

class PlatformHomePage extends StatefulWidget {
  @override
  _PlatformHomePageState createState() => _PlatformHomePageState();
}

class _PlatformHomePageState extends State<PlatformHomePage> {
  final TextEditingController _controller = TextEditingController();
  String result = '';
  bool isButtonEnabled = false;
  Map<String, int> vocab = {};
  int padId = 0;
  int unkId = 0;

  static const platform = MethodChannel('platform_detector');

  @override
  void initState() {
    super.initState();
    _loadVocab();
    _controller.addListener(() {
      setState(() {
        isButtonEnabled = _controller.text.trim().isNotEmpty;
      });
    });
  }

  Future<void> _loadVocab() async {
    try {
      final raw = await rootBundle.loadString('assets/tokenizer/vocab.txt');
      final lines = raw.split('\n');
      final map = <String, int>{};
      for (int i = 0; i < lines.length; i++) {
        final token = lines[i].trim();
        if (token.isNotEmpty) {
          map[token] = i;
        }
      }
      setState(() {
        vocab = map;
        padId = vocab['[PAD]'] ?? 0;
        unkId = vocab['[UNK]'] ?? 0;
      });
    } catch (e) {
      setState(() {
        result = 'Error loading vocab: $e';
      });
    }
  }

  List<String> _tokenize(String text) {
    return text
        .toLowerCase()
        .replaceAll(RegExp(r'[^a-z0-9 ]'), '')
        .split(' ')
        .where((t) => t.isNotEmpty)
        .toList();
  }

  List<int> _convertTokensToIds(List<String> tokens, int maxLength) {
    final ids = tokens.map((t) => vocab[t] ?? unkId).toList();
    if (ids.length < maxLength) {
      ids.addAll(List.filled(maxLength - ids.length, padId));
    }
    return ids.take(maxLength).toList();
  }

  List<int> _buildAttentionMask(List<int> ids) {
    return ids.map((id) => id == padId ? 0 : 1).toList();
  }

  Future<void> _predictPlatform() async {
    final inputText = _controller.text.trim();
    if (vocab.isEmpty) {
      setState(() {
        result = 'Tokenizer vocabulary not loaded.';
      });
      return;
    }

    final tokens = _tokenize(inputText);
    final inputIds = _convertTokensToIds(tokens, 32);
    final attentionMask = _buildAttentionMask(inputIds);

    try {
      final prediction = await platform.invokeMethod<String>('predictPlatform', {
        'input_ids': inputIds,
        'attention_mask': attentionMask,
      });
      setState(() {
        result = prediction != null
            ? "Predicted Platform: $prediction"
            : "Prediction failed (null result)";
      });
    } on PlatformException catch (e) {
      setState(() {
        result = 'Error: ${e.message}';
      });
    } catch (e) {
      setState(() {
        result = 'Unexpected error: $e';
      });
    }
  }

  void _clearInput() {
    _controller.clear();
    setState(() {
      result = '';
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: Text("Social Platform Predictor"),
        centerTitle: true,
      ),
      body: Padding(
        padding: const EdgeInsets.all(16.0),
        child: Column(
          children: [
            TextField(
              controller: _controller,
              maxLines: 3,
              decoration: InputDecoration(
                labelText: 'Enter a message...',
                border: OutlineInputBorder(),
              ),
            ),
            SizedBox(height: 16),
            Row(
              children: [
                Expanded(
                  child: ElevatedButton(
                    onPressed: isButtonEnabled ? _predictPlatform : null,
                    child: Text('Predict'),
                  ),
                ),
                SizedBox(width: 16),
                Expanded(
                  child: ElevatedButton(
                    onPressed: _clearInput,
                    child: Text('Clear'),
                  ),
                ),
              ],
            ),
            SizedBox(height: 24),
            Text(
              result,
              style: TextStyle(fontSize: 20, fontWeight: FontWeight.bold, color: Colors.deepPurple),
              textAlign: TextAlign.center,
            ),
          ],
        ),
      ),
    );
  }
}
