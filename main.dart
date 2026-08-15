import 'package:flutter/material.dart';
import 'screens/disease_scan_screen.dart';
import 'screens/voice_screen.dart';
import 'screens/market_price_screen.dart';

void main() {
  runApp(const KrishokBondhuApp());
}

class KrishokBondhuApp extends StatelessWidget {
  const KrishokBondhuApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'KrishokBondhu AI',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorSchemeSeed: Colors.green,
        useMaterial3: true,
      ),
      home: const HomeScreen(),
    );
  }
}

class HomeScreen extends StatelessWidget {
  const HomeScreen({super.key});

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text("কৃষকবন্ধু AI")),
      body: Padding(
        padding: const EdgeInsets.all(20),
        child: GridView.count(
          crossAxisCount: 1,
          mainAxisSpacing: 16,
          childAspectRatio: 3,
          children: [
            _MenuCard(
              title: "ফসলের রোগ শনাক্তকরণ",
              icon: Icons.eco,
              onTap: () => Navigator.push(
                context,
                MaterialPageRoute(builder: (_) => const DiseaseScanScreen()),
              ),
            ),
            _MenuCard(
              title: "কণ্ঠস্বর সহায়তা",
              icon: Icons.mic,
              onTap: () => Navigator.push(
                context,
                MaterialPageRoute(builder: (_) => const VoiceScreen()),
              ),
            ),
            _MenuCard(
              title: "বাজার দর",
              icon: Icons.show_chart,
              onTap: () => Navigator.push(
                context,
                MaterialPageRoute(builder: (_) => const MarketPriceScreen()),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _MenuCard extends StatelessWidget {
  final String title;
  final IconData icon;
  final VoidCallback onTap;

  const _MenuCard({required this.title, required this.icon, required this.onTap});

  @override
  Widget build(BuildContext context) {
    return Card(
      elevation: 2,
      child: InkWell(
        onTap: onTap,
        borderRadius: BorderRadius.circular(12),
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: Row(
            children: [
              Icon(icon, size: 36, color: Theme.of(context).colorScheme.primary),
              const SizedBox(width: 16),
              Text(title, style: const TextStyle(fontSize: 18, fontWeight: FontWeight.w600)),
            ],
          ),
        ),
      ),
    );
  }
}
