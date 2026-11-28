class ExerciseDefinition {
  const ExerciseDefinition({
    required this.id,
    required this.name,
    required this.description,
    required this.cameraPlacement,
    required this.safetyNote,
  });

  final String id;
  final String name;
  final String description;
  final String cameraPlacement;
  final String safetyNote;
}

const exerciseCatalog = <ExerciseDefinition>[
  ExerciseDefinition(
    id: 'push_up',
    name: '푸시업',
    description: '상체와 코어를 함께 사용하는 기본 맨몸 운동입니다.',
    cameraPlacement: '몸 전체가 보이도록 스마트폰을 몸의 옆쪽에 두고, 바닥과 수평에 가깝게 고정하세요.',
    safetyNote: '통증이 있거나 불편하면 운동을 멈추고, 무리하지 않는 범위에서 진행하세요.',
  ),
  ExerciseDefinition(
    id: 'squat',
    name: '스쿼트',
    description: '하체를 중심으로 자신의 속도에 맞춰 진행하는 맨몸 운동입니다.',
    cameraPlacement: '머리부터 발까지 보이도록 스마트폰을 몸의 옆쪽에 두고, 넘어지지 않게 고정하세요.',
    safetyNote: '주변 공간을 비우고 균형을 유지하세요. 통증이나 어지러움이 있으면 멈추세요.',
  ),
];

ExerciseDefinition exerciseDefinition(String id) {
  return exerciseCatalog.firstWhere(
    (exercise) => exercise.id == id,
    orElse: () => throw ArgumentError.value(id, 'id', '지원하지 않는 운동입니다.'),
  );
}
