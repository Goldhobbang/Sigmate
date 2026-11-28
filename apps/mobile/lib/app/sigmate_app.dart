import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import 'package:sigmate/state/app_controller.dart';
import 'package:sigmate/ui/app_shell.dart';
import 'package:sigmate/ui/onboarding_screen.dart';

class SigmateApp extends StatelessWidget {
  const SigmateApp({super.key});

  @override
  Widget build(BuildContext context) {
    final scheme = ColorScheme.fromSeed(seedColor: const Color(0xFF0F6E6B));
    final controller = context.watch<AppController>();
    return MaterialApp(
      title: 'Sigmate',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: scheme,
        scaffoldBackgroundColor: const Color(0xFFF3F0E8),
        fontFamily: 'NotoSansKR',
        useMaterial3: true,
        appBarTheme: AppBarTheme(
          backgroundColor: const Color(0xFFF3F0E8),
          foregroundColor: scheme.onSurface,
          elevation: 0,
          scrolledUnderElevation: 0,
        ),
        cardTheme: CardThemeData(
          elevation: 0,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(18),
          ),
        ),
        filledButtonTheme: FilledButtonThemeData(
          style: FilledButton.styleFrom(
            minimumSize: const Size.fromHeight(52),
            shape: RoundedRectangleBorder(
              borderRadius: BorderRadius.circular(16),
            ),
          ),
        ),
      ),
      home: !controller.ready
          ? const Scaffold(body: Center(child: CircularProgressIndicator()))
          : controller.initializationError != null
          ? Scaffold(
              body: Center(
                child: Padding(
                  padding: const EdgeInsets.all(24),
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Text(
                        controller.initializationError!,
                        textAlign: TextAlign.center,
                      ),
                      const SizedBox(height: 16),
                      FilledButton(
                        onPressed: controller.initialize,
                        child: const Text('다시 시도'),
                      ),
                    ],
                  ),
                ),
              ),
            )
          : controller.onboardingComplete
          ? const AppShell()
          : const OnboardingScreen(),
    );
  }
}
