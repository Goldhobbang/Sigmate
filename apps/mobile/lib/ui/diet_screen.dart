import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';
import 'package:sigmate/core/format.dart';
import 'package:sigmate/state/app_controller.dart';
import 'package:sigmate/ui/widgets.dart';

class DietScreen extends StatefulWidget {
  const DietScreen({super.key});

  @override
  State<DietScreen> createState() => _DietScreenState();
}

class _DietScreenState extends State<DietScreen> {
  final _description = TextEditingController();
  final _kcal = TextEditingController();
  String? _error;

  @override
  void dispose() {
    _description.dispose();
    _kcal.dispose();
    super.dispose();
  }

  Future<void> _save() async {
    final description = _description.text.trim();
    if (description.isEmpty) {
      setState(() => _error = '먹은 내용을 입력하세요.');
      return;
    }
    int? kcal;
    final rawKcal = _kcal.text.trim();
    if (rawKcal.isNotEmpty) {
      kcal = int.tryParse(rawKcal);
      if (kcal == null || kcal < 0) {
        setState(() => _error = '열량은 0 이상의 정수로 직접 입력하세요.');
        return;
      }
    }
    await context.read<AppController>().addDiet(description, kcal);
    _description.clear();
    _kcal.clear();
    setState(() => _error = null);
  }

  @override
  Widget build(BuildContext context) {
    final entries = context.watch<AppController>().dietEntries;
    return Scaffold(
      appBar: const SigmateAppBar(title: '식단'),
      body: MobileFrame(
        child: ListView(
          padding: const EdgeInsets.fromLTRB(20, 8, 20, 24),
          children: [
            const NoticeBanner(message: '식단 추천이나 영양 분석을 하지 않습니다. 기록은 이 기기에만 저장되고 서버로 전송되지 않습니다.'),
            const SizedBox(height: 16),
            TextField(
              controller: _description,
              decoration: const InputDecoration(labelText: '먹은 내용', border: OutlineInputBorder()),
            ),
            const SizedBox(height: 8),
            TextField(
              controller: _kcal,
              keyboardType: TextInputType.number,
              decoration: const InputDecoration(labelText: '열량 kcal, 직접 입력', border: OutlineInputBorder()),
            ),
            if (_error != null) ...[
              const SizedBox(height: 8),
              Text(_error!, style: TextStyle(color: Theme.of(context).colorScheme.error)),
            ],
            const SizedBox(height: 8),
            FilledButton(onPressed: _save, child: const Text('이 기기에 저장')),
            const SizedBox(height: 16),
            if (entries.isEmpty) const Text('저장된 식단 기록이 없습니다.'),
            for (final entry in entries)
              Padding(
                padding: const EdgeInsets.only(bottom: 8),
                child: SectionCard(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(entry.description),
                      Text(entry.kcal == null ? '열량 미입력' : '${entry.kcal} kcal · 직접 입력'),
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
