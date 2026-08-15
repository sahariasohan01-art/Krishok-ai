import 'package:flutter/material.dart';
import '../services/api_service.dart';

class MarketPriceScreen extends StatefulWidget {
  const MarketPriceScreen({super.key});
  @override
  State<MarketPriceScreen> createState() => _MarketPriceScreenState();
}

class _MarketPriceScreenState extends State<MarketPriceScreen> {
  final _cropController = TextEditingController(text: "rice");
  bool _loading = false;
  Map<String, dynamic>? _data;
  String? _error;

  Future<void> _fetchPrice() async {
    setState(() {
      _loading = true;
      _error = null;
      _data = null;
    });
    try {
      final result = await ApiService.getMarketPrice(_cropController.text.trim());
      setState(() => _data = result);
    } catch (e) {
      setState(() => _error = "সমস্যা হয়েছে। আবার চেষ্টা করুন।\n($e)");
    } finally {
      setState(() => _loading = false);
    }
  }

  @override
  void initState() {
    super.initState();
    _fetchPrice();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text("বাজার দর")),
      body: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          children: [
            Row(
              children: [
                Expanded(
                  child: TextField(
                    controller: _cropController,
                    decoration: const InputDecoration(labelText: "ফসলের নাম (crop)"),
                  ),
                ),
                const SizedBox(width: 8),
                ElevatedButton(onPressed: _fetchPrice, child: const Text("খুঁজুন")),
              ],
            ),
            const SizedBox(height: 24),
            if (_loading) const CircularProgressIndicator(),
            if (_error != null) Text(_error!, style: const TextStyle(color: Colors.red)),
            if (_data != null) _buildResult(_data!),
          ],
        ),
      ),
    );
  }

  Widget _buildResult(Map<String, dynamic> data) {
    return Expanded(
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Card(
            color: Colors.green.shade50,
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Text(
                data["recommendation_bn"] ?? "",
                style: const TextStyle(fontSize: 16, fontWeight: FontWeight.w600),
              ),
            ),
          ),
          const SizedBox(height: 16),
          const Text("সাম্প্রতিক দাম (History)", style: TextStyle(fontWeight: FontWeight.bold)),
          Expanded(
            child: ListView.builder(
              itemCount: (data["history"] as List).length,
              itemBuilder: (context, i) {
                final point = data["history"][i];
                return ListTile(
                  dense: true,
                  title: Text("৳${point["price_per_maund"]} / মণ"),
                  subtitle: Text(point["date"].toString()),
                );
              },
            ),
          ),
        ],
      ),
    );
  }
}
