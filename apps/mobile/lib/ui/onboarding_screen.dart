import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import 'package:sigmate/state/app_controller.dart';
import 'package:sigmate/ui/widgets.dart';

class OnboardingScreen extends StatefulWidget {
  const OnboardingScreen({super.key});

  @override
  State<OnboardingScreen> createState() => _OnboardingScreenState();
}

class _OnboardingScreenState extends State<OnboardingScreen> {
  static const _pages = [
    (
      icon: Icons.route_outlined,
      title: '내 페이스로 이어가는 운동',
      description: '푸시업과 스쿼트를 선택하고, 짧은 세션부터 편하게 시작해 보세요.',
    ),
    (
      icon: Icons.camera_alt_outlined,
      title: '카메라로 관절을 읽습니다',
      description: 'Android에서는 MediaPipe로 관절을 읽고 규칙으로 횟수를 셉니다. 영상은 저장하지 않으며, 학습된 자세 점수는 없습니다.',
    ),
    (
      icon: Icons.bookmark_border,
      title: '기록은 이 기기에 저장',
      description: '운동 시간과 반복 횟수(자동 측정 또는 직접 입력)를 기기에 보관합니다. 계정이나 서버 연결은 필요하지 않습니다.',
    ),
  ];

  int _page = 0;
  bool _saving = false;
  String? _error;

  Future<void> _continue() async {
    if (_page < _pages.length - 1) {
      setState(() {
        _page += 1;
        _error = null;
      });
      return;
    }

    setState(() {
      _saving = true;
      _error = null;
    });
    try {
      await context.read<AppController>().completeOnboarding();
    } catch (error) {
      if (mounted) {
        setState(() => _error = '시작 설정을 저장하지 못했습니다. 다시 시도해 주세요. ($error)');
      }
    } finally {
      if (mounted) {
        setState(() => _saving = false);
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final page = _pages[_page];
    return Scaffold(
      body: SafeArea(
        child: MobileFrame(
          child: Padding(
            padding: const EdgeInsets.all(24),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Align(
                  alignment: Alignment.centerLeft,
                  child: Text(
                    'SIGMATE',
                    style: Theme.of(context).textTheme.labelLarge,
                  ),
                ),
                const Spacer(),
                Icon(
                  page.icon,
                  size: 72,
                  color: Theme.of(context).colorScheme.primary,
                ),
                const SizedBox(height: 28),
                Text(
                  page.title,
                  style: Theme.of(context).textTheme.headlineSmall,
                  textAlign: TextAlign.center,
                ),
                const SizedBox(height: 12),
                Text(page.description, textAlign: TextAlign.center),
                const Spacer(),
                Row(
                  mainAxisAlignment: MainAxisAlignment.center,
                  children: [
                    for (var index = 0; index < _pages.length; index++)
                      Container(
                        width: 8,
                        height: 8,
                        margin: const EdgeInsets.symmetric(horizontal: 4),
                        decoration: BoxDecoration(
                          color: index == _page
                              ? Theme.of(context).colorScheme.primary
                              : Theme.of(context).colorScheme.outlineVariant,
                          shape: BoxShape.circle,
                        ),
                      ),
                  ],
                ),
                const SizedBox(height: 20),
                if (_error != null) ...[
                  Text(
                    _error!,
                    style: TextStyle(
                      color: Theme.of(context).colorScheme.error,
                    ),
                  ),
                  const SizedBox(height: 8),
                ],
                FilledButton(
                  onPressed: _saving ? null : _continue,
                  child: Text(
                    _saving
                        ? '저장 중'
                        : _page == _pages.length - 1
                        ? '시작하기'
                        : '다음',
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
