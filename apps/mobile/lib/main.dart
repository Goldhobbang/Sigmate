import 'dart:async';

import 'package:material_ui/material_ui.dart';
import 'package:flutter/semantics.dart';
import 'package:provider/provider.dart';
import 'package:sigmate/app/sigmate_app.dart';
import 'package:sigmate/state/app_controller.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  SemanticsBinding.instance.ensureSemantics();
  runApp(const SigmateRoot());
}

class SigmateRoot extends StatelessWidget {
  const SigmateRoot({super.key});

  @override
  Widget build(BuildContext context) {
    return ChangeNotifierProvider(
      create: (_) {
        final controller = AppController();
        unawaited(controller.initialize());
        return controller;
      },
      child: const SigmateApp(),
    );
  }
}
