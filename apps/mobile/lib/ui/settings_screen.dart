import 'package:material_ui/material_ui.dart';
import 'package:provider/provider.dart';
import 'package:sigmate/state/app_controller.dart';
import 'package:sigmate/ui/widgets.dart';

class SettingsScreen extends StatefulWidget {
  const SettingsScreen({super.key});

  @override
  State<SettingsScreen> createState() => _SettingsScreenState();
}

class _SettingsScreenState extends State<SettingsScreen> {
  late final TextEditingController _url;

  @override
  void initState() {
    super.initState();
    _url = TextEditingController(text: context.read<AppController>().api.baseUrl);
  }

  @override
  void dispose() {
    _url.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final controller = context.watch<AppController>();
    return Scaffold(
      appBar: AppBar(title: const Text('설정')),
      body: MobileFrame(
        child: ListView(
          padding: const EdgeInsets.fromLTRB(20, 8, 20, 24),
          children: [
            const NoticeBanner(message: 'JWT 인증은 구현되지 않았습니다. 개발 API는 인증 없이 열려 있으며 production 모드로는 시작하지 않습니다.'),
            const SizedBox(height: 16),
            TextField(
              controller: _url,
              decoration: const InputDecoration(
                labelText: 'API 주소',
                border: OutlineInputBorder(),
                helperText: '운동 세션만 이 주소로 저장합니다. 식단과 회복 기록은 전송하지 않습니다.',
              ),
            ),
            const SizedBox(height: 8),
            FilledButton(
              onPressed: () => controller.saveApiBaseUrl(_url.text),
              child: const Text('주소 저장 후 다시 연결'),
            ),
            const SizedBox(height: 16),
            SectionCard(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Text(controller.apiMessage ?? '연결 상태 없음'),
                  const SizedBox(height: 8),
                  const Text('화면의 시각은 기기 시간대이고, 서버 저장 시각은 UTC입니다.'),
                  const SizedBox(height: 8),
                  const Text('앱 버전 0.1.0. 자세 교정 모델은 포함되어 있지 않습니다.'),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}
