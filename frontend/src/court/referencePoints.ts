/**
 * FIBA standard court: 28 m × 15 m.
 * Origin: bottom-left corner (x=0, y=0). x → length axis, y → width axis.
 *
 * Reference points catalogue — the user picks any ≥ 4 visible ones. Keep in sync with
 * playreveal/court/landmarks.py (tests/unit/test_court_landmarks.py). The texts (point and group
 * labels) live in i18n/translations.ts under courtPoints / courtGroups, by id (#124).
 */
export interface RefPoint {
  id: string;
  /** Key of courtGroups in translations.ts, and of GROUP_COLORS. */
  group: string;
  x_m: number;
  y_m: number;
}

export const REFERENCE_POINTS: RefPoint[] = [
  // Corners
  { id: 'c_bl', group: 'corners', x_m: 0, y_m: 0 },
  { id: 'c_br', group: 'corners', x_m: 28, y_m: 0 },
  { id: 'c_tr', group: 'corners', x_m: 28, y_m: 15 },
  { id: 'c_tl', group: 'corners', x_m: 0, y_m: 15 },

  // Midcourt: the halfway line on both touchlines, the centre and the centre circle (radius 1.80 m)
  { id: 'm_bl', group: 'midcourt', x_m: 14, y_m: 0 },
  { id: 'm_br', group: 'midcourt', x_m: 14, y_m: 15 },
  { id: 'm_c', group: 'midcourt', x_m: 14, y_m: 7.5 },
  { id: 'cc_b', group: 'midcourt', x_m: 14, y_m: 5.7 },
  { id: 'cc_t', group: 'midcourt', x_m: 14, y_m: 9.3 },

  // Free-throw line: its ends on the lane sides (FIBA key 4.90 m wide: y = 5.05 / 9.95) and its centre
  { id: 'ft_l_b', group: 'elbowLeft', x_m: 5.8, y_m: 5.05 },
  { id: 'ft_l_t', group: 'elbowLeft', x_m: 5.8, y_m: 9.95 },
  { id: 'ft_l_c', group: 'elbowLeft', x_m: 5.8, y_m: 7.5 },
  { id: 'ft_r_b', group: 'elbowRight', x_m: 22.2, y_m: 5.05 },
  { id: 'ft_r_t', group: 'elbowRight', x_m: 22.2, y_m: 9.95 },
  { id: 'ft_r_c', group: 'elbowRight', x_m: 22.2, y_m: 7.5 },

  // Paint area — baseline corners only (foul-line corners = elbows above)
  { id: 'ln_l_bb', group: 'paintLeft', x_m: 0, y_m: 5.05 },
  { id: 'ln_l_bt', group: 'paintLeft', x_m: 0, y_m: 9.95 },
  { id: 'ln_r_bb', group: 'paintRight', x_m: 28, y_m: 5.05 },
  { id: 'ln_r_bt', group: 'paintRight', x_m: 28, y_m: 9.95 },

  // 3-point line: the straight lines run 0.90 m from the sidelines and meet the baseline; the top of
  // the arc is 6.75 m from the hoop (1.575 m from the baseline)
  { id: '3p_l_b', group: 'threeLeft', x_m: 0, y_m: 0.9 },
  { id: '3p_l_t', group: 'threeLeft', x_m: 0, y_m: 14.1 },
  { id: '3p_l_c', group: 'threeLeft', x_m: 8.325, y_m: 7.5 },
  { id: '3p_r_b', group: 'threeRight', x_m: 28, y_m: 0.9 },
  { id: '3p_r_t', group: 'threeRight', x_m: 28, y_m: 14.1 },
  { id: '3p_r_c', group: 'threeRight', x_m: 19.675, y_m: 7.5 },
];

/** Colour per group for the dot rendered on canvas. */
export const GROUP_COLORS: Record<string, string> = {
  corners: '#f97316', // orange
  midcourt: '#a78bfa', // violet
  elbowLeft: '#34d399', // emerald
  elbowRight: '#34d399',
  paintLeft: '#60a5fa', // blue
  paintRight: '#60a5fa',
  threeLeft: '#fbbf24', // amber
  threeRight: '#fbbf24',
};
