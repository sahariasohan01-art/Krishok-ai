import 'dart:io';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import '../services/api_service.dart';

class DiseaseScanScreen extends StatefulWidget {
  const DiseaseScanScreen({super.key});
  @override
  State<DiseaseScanScreen> createState() => _DiseaseScanScreenState();
}

class _DiseaseScanScreenState extends State<DiseaseScanScreen> {
  File? _image;
  bool _loading = false;
  Map<String, dynamic>? _result;
  String? _error;

  final ImagePicker _picker = ImagePicker();

  Future<void> _pickImage(ImageSource source) async {
    final picked = await _picker.pickImage(
      source: source,
      maxWidth: 1024,
      imageQuality: 85,
    );
    if (picked == null) return;
    setState(() => _image = File(picked.path));
    await _uploadImage(_image!);
  }

  Future<void> _uploadImage(File image) async {
    setState(() {
      _loading = true;
      _result = null;
      _error = null;
    });
    try {
      final result = await ApiService.predictDisease(image);
      setState(() => _result = result);
    } catch (e) {
      setState(() => _error = "সমস্যা হয়েছে। আবার চেষ্টা করুন।\n($e)");
    } finally {
      setState(() => _loading = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text("ফসলের রোগ শনাক্তকরণ")),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(16),
        child: Column(
          children: [
            if (_image != null)
              ClipRRect(
                borderRadius: BorderRadius.circular(12),
                child: Image.file(_image!, height: 220, fit: BoxFit.cover),
              ),
            const SizedBox(height: 16),
            Row(
              mainAxisAlignment: MainAxisAlignment.spaceEvenly,
              children: [
                ElevatedButton.icon(
                  onPressed: () => _pickImage(ImageSource.camera),
                  icon: const Icon(Icons.camera_alt),
                  label: const Text("ছবি তুলুন"),
                ),
                ElevatedButton.icon(
                  onPressed: () => _pickImage(ImageSource.gallery),
                  icon: const Icon(Icons.photo_library),
                  label: const Text("গ্যালারি থেকে"),
                ),
              ],
            ),
            const SizedBox(height: 24),
            if (_loading) const CircularProgressIndicator(),
            if (_error != null)
              Text(_error!, style: const TextStyle(color: Colors.red)),
            if (_result != null) _buildResultCard(_result!),
          ],
        ),
      ),
    );
  }

  Widget _buildResultCard(Map<String, dynamic> result) {
    final top = result["top_prediction"];
    final treatment = top["treatment"];
    return Card(
      elevation: 3,
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              treatment?["bn_name"] ?? top["label"],
              style: const TextStyle(fontSize: 18, fontWeight: FontWeight.bold),
            ),
            Text("নির্ভুলতা: ${(top["confidence"] * 100).toStringAsFixed(1)}%"),
            const SizedBox(height: 8),
            if (treatment != null) Text(treatment["advice_bn"]),
          ],
        ),
      ),
    );
  }
}
