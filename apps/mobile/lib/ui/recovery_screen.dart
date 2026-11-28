import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';
import 'package:sigmate/core/format.dart';
import 'package:sigmate/state/app_controller.dart';
import 'package:sigmate/ui/widgets.dart';

class RecoveryScreen extends StatefulWidget {
  const RecoveryScreen({super.key});

  @override
  State<RecoveryScreen> createState() => _RecoveryScreenState();
}

class _RecoveryScreenState extends State<RecoveryScreen> {
  double _sleep = 7;
  double _soreness = 0;
  final _note = TextEditingController();

  @override
  void dispose() {
    _note.dispose();
    super.dispose();
  }

  Future<void> _save() async {
    await context.read<AppController>().addRecovery(
      sleepHours: _sleep,
      soreness: _soreness.round(),
      note: _note.text,
    );
    _note.clear();
  }

  @override
  Widget build(BuildContext context) {
    final entries = context.watch<AppController>().recoveryEntries;
    final weekAgo = DateTime.now().toUtc().subtract(const Duration(days: 7));
    final weeklyCount = entries.where((entry) => !entry.recordedAt.isBefore(weekAgo)).length;
    return Scaffold(
      appBar: const SigmateAppBar(title: '회복'),
      body: MobileFrame(
        child: ListView(
          padding: const EdgeInsets.fromLTRB(20, 8, 20, 24),
          children: [
            const NoticeBanner(message: '수면과 통증은 자가 보고입니다. 의학적 진단, 부상 판정, 치료 권고를 하지 않습니다. 서버로 전송되지 않습니다.'),
            const SizedBox(height: 16),
            Text('최근 7일 자가 기록 $weeklyCount건. 자동 주간 리포트는 만들지 않습니다.'),
            const SizedBox(height: 12),
            Text('수면 ${_sleep.toStringAsFixed(1)}시간'),
            Slider(value: _sleep, min: 0, max: 14, divisions: 28, label: _sleep.toStringAsFixed(1), onChanged: (value) => setState(() => _sleep = value)),
            Text('근육통 자가 점수 ${_soreness.round()} / 10'),
            Slider(value: _soreness, min: 0, max: 10, divisions: 10, label: '${_soreness.round()}', onChanged: (value) => setState(() => _soreness = value)),
            TextField(
              controller: _note,
              maxLines: 3,
              decoration: const InputDecoration(labelText: '메모', border: OutlineInputBorder()),
            ),
            const SizedBox(height: 8),
            FilledButton(onPressed: _save, child: const Text('이 기기에 저장')),
            const SizedBox(height: 16),
            if (entries.isEmpty) const Text('저장된 회복 기록이 없습니다.'),
            for (final entry in entries)
              Padding(
                padding: const EdgeInsets.only(bottom: 8),
                child: SectionCard(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text('수면 ${entry.sleepHours.toStringAsFixed(1)}시간 · 근육통 ${entry.soreness}/10'),
                      if (entry.note.isNotEmpty) Text(entry.note),
                      Text(formatLocal(entry.recordedAt), style: Theme.of(context).textTheme.bodySmall),
                    ],
                  ),
                ),
              ),
          ],
        ),
      ),
    );
  }
}
