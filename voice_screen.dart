import 'dart:io';
import 'package:flutter/material.dart';
import 'package:record/record.dart';
import 'package:audioplayers/audioplayers.dart';
import 'package:path_provider/path_provider.dart';
import '../services/api_service.dart';

class VoiceScreen extends StatefulWidget {
  const VoiceScreen({super.key});
  @override
  State<VoiceScreen> createState() => _VoiceScreenState();
}

class _VoiceScreenState extends State<VoiceScreen> {
  final _recorder = AudioRecorder();
  final _player = AudioPlayer();

  bool _isRecording = false;
  bool _loading = false;
  String? _transcript;
  String? _replyText;
  String? _error;

  Future<void> _startRecording() async {
    if (!await _recorder.hasPermission()) return;
    final dir = await getTemporaryDirectory();
    final path = "${dir.path}/voice_query.wav";
    await _recorder.start(
      const RecordConfig(encoder: AudioEncoder.wav, sampleRate: 16000, numChannels: 1),
      path: path,
    );
    setState(() => _isRecording = true);
  }

  Future<void> _stopRecordingAndSend() async {
    final path = await _recorder.stop();
    setState(() => _isRecording = false);
    if (path == null) return;

    setState(() {
      _loading = true;
      _error = null;
      _transcript = null;
      _replyText = null;
    });

    try {
      final response = await ApiService.voiceQuery(File(path));
      final transcript = response.headers["x-transcript"];
      final replyText = response.headers["x-reply-text"];

      final dir = await getTemporaryDirectory();
      final replyFile = File("${dir.path}/reply.mp3");
      await replyFile.writeAsBytes(response.bodyBytes);

      setState(() {
        _transcript = transcript;
        _replyText = replyText;
      });

      await _player.play(DeviceFileSource(replyFile.path));
    } catch (e) {
      setState(() => _error = "সমস্যা হয়েছে। আবার চেষ্টা করুন।\n($e)");
    } finally {
      setState(() => _loading = false);
    }
  }

  @override
  void dispose() {
    _recorder.dispose();
    _player.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text("কণ্ঠস্বর সহায়তা")),
      body: Center(
        child: Padding(
          padding: const EdgeInsets.all(24),
          child: Column(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              GestureDetector(
                onTapDown: (_) => _startRecording(),
                onTapUp: (_) => _stopRecordingAndSend(),
                onTapCancel: () => _recorder.stop(),
                child: CircleAvatar(
                  radius: 48,
                  backgroundColor: _isRecording ? Colors.red : Colors.green,
                  child: const Icon(Icons.mic, size: 40, color: Colors.white),
                ),
              ),
              const SizedBox(height: 16),
              Text(_isRecording ? "শুনছি..." : "কথা বলতে চেপে ধরুন"),
              const SizedBox(height: 24),
              if (_loading) const CircularProgressIndicator(),
              if (_error != null) Text(_error!, style: const TextStyle(color: Colors.red)),
              if (_transcript != null) ...[
                const SizedBox(height: 16),
                Text("আপনি বলেছেন: $_transcript", style: const TextStyle(fontStyle: FontStyle.italic)),
              ],
              if (_replyText != null) ...[
                const SizedBox(height: 8),
                Text(_replyText!, style: const TextStyle(fontSize: 16, fontWeight: FontWeight.w600)),
              ],
            ],
          ),
        ),
      ),
    );
  }
}
