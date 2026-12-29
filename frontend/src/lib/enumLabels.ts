import type { Team, TeamResponse } from '../api/types';
import type { Translations } from '../i18n/translations';

/** How a team is called: by the name that somebody gave it, or A or B. */
export function teamName(t: Translations, team: Team, teams: Pick<TeamResponse, 'team' | 'name'>[]): string {
  return teams.find((one) => one.team === team)?.name ?? (team === 'A' ? t.teamA : t.teamB);
}

/** Label of a DetectionClass (PLAYER, BALL, REFEREE, OTHER); unknown values as they are. */
export function detectionClassLabel(t: Translations, cls: string): string {
  const labels: Record<string, string> = {
    PLAYER: t.classPlayer,
    BALL: t.classBall,
    REFEREE: t.classReferee,
    OTHER: t.classOther,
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
