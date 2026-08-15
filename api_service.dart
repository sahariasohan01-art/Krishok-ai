import 'dart:convert';
import 'dart:io';
import 'package:http/http.dart' as http;

/// Central place to configure and call the KrishokBondhu backend.
/// Change [apiBaseUrl] to point at your deployed FastAPI backend
/// (use http://10.0.2.2:8000 for Android emulator hitting localhost).
class ApiService {
  static const String apiBaseUrl = "https://api.krishokbondhu.ai";

  static Future<Map<String, dynamic>> predictDisease(File imageFile) async {
    final uri = Uri.parse("$apiBaseUrl/predict-disease");
    final request = http.MultipartRequest("POST", uri)
      ..files.add(await http.MultipartFile.fromPath("file", imageFile.path));

    final streamedResponse = await request.send();
    final response = await http.Response.fromStream(streamedResponse);

    if (response.statusCode != 200) {
      throw Exception("Server error: ${response.statusCode} ${response.body}");
    }
    return jsonDecode(response.body) as Map<String, dynamic>;
  }

  static Future<Map<String, dynamic>> getMarketPrice(String crop, {String? district}) async {
    final uri = Uri.parse("$apiBaseUrl/market-price").replace(queryParameters: {
      "crop": crop,
      if (district != null) "district": district,
    });
    final response = await http.get(uri);
    if (response.statusCode != 200) {
      throw Exception("Server error: ${response.statusCode} ${response.body}");
    }
    return jsonDecode(response.body) as Map<String, dynamic>;
  }

  /// Sends a recorded voice clip, returns the raw MP3 reply bytes plus
  /// the transcript/reply text from response headers.
  static Future<http.Response> voiceQuery(File audioFile) async {
    final uri = Uri.parse("$apiBaseUrl/voice-query");
    final request = http.MultipartRequest("POST", uri)
      ..files.add(await http.MultipartFile.fromPath("file", audioFile.path));

    final streamedResponse = await request.send();
    final response = await http.Response.fromStream(streamedResponse);
    if (response.statusCode != 200) {
      throw Exception("Server error: ${response.statusCode} ${response.body}");
    }
    return response;
  }
}
