import type { Translations } from '../i18n/translations';

/** Label of a TeamScope as it comes from the API (TEAM_A, TEAM_B, BOTH); unknown values as they are. */
export function teamScopeLabel(t: Translations, scope: string): string {
  const labels: Record<string, string> = {
    TEAM_A: t.teamAOnly,
    TEAM_B: t.teamBOnly,
    BOTH: t.bothTeams,
  };
  return labels[scope] ?? scope;
}

/** Label of a DetectionClass (PLAYER, BALL, REFEREE); unknown values as they are. */
export function detectionClassLabel(t: Translations, cls: string): string {
  const labels: Record<string, string> = {
    PLAYER: t.classPlayer,
    BALL: t.classBall,
    REFEREE: t.classReferee,
  };
  return labels[cls] ?? cls;
}

/** Label of an AnalysisStep key (playreveal/pipeline/steps.py); unknown values as they are. */
export function analysisStepLabel(t: Translations, step: string): string {
  const labels: Record<string, string> = t.analysisSteps;
  return labels[step] ?? step;
}

/** Label of a GameStatus (UPLOADED … FAILED); unknown values as they are. */
export function gameStatusLabel(t: Translations, status: string): string {
  const labels: Record<string, string> = {
    UPLOADED: t.statusUploaded,
    TEAM_ASSIGNMENT: t.statusTeamAssignment,
    READY: t.statusReady,
    ANALYZING: t.statusAnalyzing,
    DONE: t.statusDone,
    FAILED: t.statusFailed,
  };
  return labels[status] ?? status;
}

/** Label of a court reference-point group (translations.ts; tests check every id has one); unknown ids as they are. */
export function courtGroupLabel(t: Translations, group: string): string {
  return (t.courtGroups as Record<string, string>)[group] ?? group;
}

/** Label of a court reference point by id; unknown ids as they are. */
export function courtPointLabel(t: Translations, id: string): string {
  return (t.courtPoints as Record<string, string>)[id] ?? id;
}
