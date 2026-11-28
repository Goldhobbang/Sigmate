import 'package:material_ui/material_ui.dart';
import 'package:sigmate/ui/app_shell.dart';

class SigmateApp extends StatelessWidget {
  const SigmateApp({super.key});

  @override
  Widget build(BuildContext context) {
    final scheme = ColorScheme.fromSeed(seedColor: const Color(0xFF0F6E6B));
    return MaterialApp(
      title: 'Sigmate',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: scheme,
        scaffoldBackgroundColor: const Color(0xFFF3F0E8),
        fontFamily: 'NotoSansKR',
        appBarTheme: AppBarTheme(
          backgroundColor: const Color(0xFFF3F0E8),
          foregroundColor: scheme.onSurface,
          elevation: 0,
          scrolledUnderElevation: 0,
        ),
      ),
      home: const AppShell(),
    );
  }
}
