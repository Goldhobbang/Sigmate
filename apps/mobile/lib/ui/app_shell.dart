import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import 'package:sigmate/state/app_controller.dart';
import 'package:sigmate/ui/diet_screen.dart';
import 'package:sigmate/ui/exercise_select_screen.dart';
import 'package:sigmate/ui/history_screen.dart';
import 'package:sigmate/ui/home_screen.dart';
import 'package:sigmate/ui/recovery_screen.dart';

class AppShell extends StatelessWidget {
  const AppShell({super.key});

  @override
  Widget build(BuildContext context) {
    final controller = context.watch<AppController>();
    final wide = MediaQuery.sizeOf(context).width >= 840;
    const destinations = [
      HomeScreen(),
      ExerciseSelectScreen(),
      HistoryScreen(),
      DietScreen(),
      RecoveryScreen(),
    ];
    const items = [
      (Icons.home_outlined, '홈'),
      (Icons.fitness_center, '운동'),
      (Icons.history, '기록'),
      (Icons.restaurant_outlined, '식단'),
      (Icons.nightlight_outlined, '회복'),
    ];
    if (wide) {
      return Scaffold(
        body: Row(
          children: [
            NavigationRail(
              selectedIndex: controller.tabIndex,
              onDestinationSelected: controller.setTab,
              labelType: NavigationRailLabelType.all,
              destinations: [
                for (final item in items)
                  NavigationRailDestination(
                    icon: Icon(item.$1),
                    label: Text(item.$2),
                  ),
              ],
            ),
            const VerticalDivider(width: 1),
            Expanded(child: destinations[controller.tabIndex]),
          ],
        ),
      );
    }
    return Scaffold(
      body: destinations[controller.tabIndex],
      bottomNavigationBar: NavigationBar(
        selectedIndex: controller.tabIndex,
        onDestinationSelected: controller.setTab,
        destinations: [
          for (final item in items)
            NavigationDestination(icon: Icon(item.$1), label: item.$2),
        ],
      ),
    );
  }
}
