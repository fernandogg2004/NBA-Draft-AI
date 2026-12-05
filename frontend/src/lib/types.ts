/** Types mirroring the FastAPI responses (api/main.py -> nba_draft/service.py). */

export const TIER_KEYS = ["none", "fringe", "rotation", "starter", "star"] as const;
export type TierKey = (typeof TIER_KEYS)[number];

export const TIER_LABELS: Record<TierKey, string> = {
  none: "Sin NBA",
  fringe: "Marginal",
  rotation: "Rotación",
  starter: "Titular",
  star: "Estrella",
};

export const SKILL_KEYS = [
  "scoring",
  "shooting",
  "playmaking",
  "rebounding",
  "rim_protection",
  "perimeter_defense",
  "size",
] as const;
export type SkillKey = (typeof SKILL_KEYS)[number];

export const SKILL_SHORT: Record<SkillKey, string> = {
  scoring: "Anotación",
  shooting: "Tiro",
  playmaking: "Pase",
  rebounding: "Rebote",
  rim_protection: "Aro",
  perimeter_defense: "Robos",
  size: "Físico",
};

export interface Meta {
  created_at: string;
  draft_year: number;
  college_season: number;
  nba_season: string;
  nba_data_as_of: string | null;
  standings_as_of: string | null;
  last_resolved_college_season: number;
  n_prospects: number;
  tiers: { key: TierKey; label: string }[];
  skills: { key: SkillKey; label: string }[];
  conferences: string[];
}

export interface Prospect {
  rank: number;
  rank_lo: number | null;
  rank_hi: number | null;
  athlete_id: number;
  name: string;
  team: string;
  conference: string | null;
  position: string | null;
  pos_group: "G" | "F" | "C";
  class_year: number;
  height_in: number | null;
  weight_lb: number | null;
  rec_rank: number | null;
  rec_stars: number | null;
  ev: number;
  p_none: number;
  p_fringe: number;
  p_rotation: number;
  p_starter: number;
  p_star: number;
  p_rotation_plus: number;
  p_starter_plus: number;
  p_drafted: number;
  d_undrafted: number;
  d_second_round: number;
  d_late_first: number;
  d_lottery: number;
  market_rank: number;
  skill_scoring: number;
  skill_shooting: number;
  skill_playmaking: number;
  skill_rebounding: number;
  skill_rim_protection: number;
  skill_perimeter_defense: number;
  skill_size: number;
  gp: number | null;
  mpg_now: number | null;
  ppg: number | null;
  rpg: number | null;
  apg: number | null;
  spg: number | null;
  bpg: number | null;
  ts: number | null;
  fg3_pct_now: number | null;
  fg3a_now: number | null;
  ft_pct_now: number | null;
  used_prev_season: boolean;
  rank_prev: number | null;
  rank_delta: number | null;
  trend_since: string | null;
}

export interface ProspectPage {
  total: number;
  rows: Prospect[];
}

export interface Driver {
  feature: string;
  label: string;
  value: number | null;
  contribution: number;
  lower_is_better: boolean;
}

export interface Comp {
  comp_rank: number;
  similarity: number;
  name: string;
  season: number;
  team: string;
  pick: number | null;
  tier: TierKey;
  vorp_window: number;
  resolved: boolean;
}

export interface HistoryPoint {
  date: string;
  rank: number;
  ev: number;
  market_rank: number;
}

export interface ProspectDetail {
  prospect: Prospect;
  drivers: Driver[];
  comps: Comp[];
  history: HistoryPoint[];
}

export interface Need {
  skill: SkillKey;
  label: string;
  coverage: number;
  rank: number;
  need: number;
}

export interface TeamSummary {
  team_abbr: string;
  team_name: string;
  conference: string;
  wins: number;
  losses: number;
  projected_pick: number;
  expected_pick: number | null;
  p_top4: number | null;
  picks: OwnedPick[];
  top_needs: string[];
}

export interface OwnedPick {
  pick: number;
  round: number;
  via: string | null;
}

export interface PickOdds {
  seed: number;
  expected_pick: number;
  p_first: number;
  p_top4: number;
  pick_dist: number[];
}

export interface NbaPlayer {
  team_abbr: string;
  nba_id: number;
  name: string;
  position: string | null;
  age: number | null;
  height_in: number | null;
  pooled_minutes: number | null;
  minutes_now: number | null;
  ebpm_now: number | null;
  skill_scoring: number | null;
  skill_shooting: number | null;
  skill_playmaking: number | null;
  skill_rebounding: number | null;
  skill_rim_protection: number | null;
  skill_perimeter_defense: number | null;
  skill_size: number | null;
}

export interface Finances {
  mode: "contender" | "rebuild" | "neutral";
  mode_label: string;
  payroll_usd: number | null;
  cap_status: string | null;
  cba_season: string;
  assumptions: string[];
}

export interface TeamDetail {
  team: Omit<TeamSummary, "top_needs" | "expected_pick" | "p_top4" | "picks">;
  odds: PickOdds | Record<string, never>;
  picks: OwnedPick[];
  finances: Finances;
  needs: Need[];
  roster: NbaPlayer[];
}

export interface Recommendation extends Prospect {
  team_rank: number;
  fit: number;
  team_score: number;
  likely_available: boolean;
  fills: string[];
  value_usd: number;
  surplus_usd: number;
  reason: string;
}

export interface TeamBoard {
  team: string;
  pick: number;
  fit_weight: number;
  available_only: boolean;
  financial_weight: number;
  finances: Finances;
  rookie_cost_usd: number;
  needs: Need[];
  rows: Recommendation[];
}

export interface ModelReport {
  talent: {
    test_seasons: number[];
    n_test_rows: number;
    n_test_drafted: number;
    auc_rotation_plus: number;
    ece_rotation_plus: number;
    spearman_drafted_model: number;
    spearman_drafted_draft_order: number;
    top30_hits_model: number;
    top30_hits_draft_first_round: number;
  };
  market: {
    test_seasons: number[];
    auc_drafted: number;
    ece_drafted: number;
    spearman_pick: number;
  };
  early_season: (ModelReport["talent"] & { as_of: string }) | null;
  draft_review: {
    draft_year: number;
    board_date: string;
    n_drafted_on_board: number;
    spearman_model_vs_pick: number;
    spearman_market_vs_pick: number;
    lottery_in_model_top14: number;
    lottery_in_market_top14: number;
  } | null;
  tier_values: Record<TierKey, number>;
  importance: { feature: string; label: string; share: number }[];
  data: {
    college_player_seasons: number;
    talent_training_rows: number;
    talent_training_seasons: [number, number];
    market_training_rows: number;
    nba_players_linked: number;
    prospects: number;
    nba_players: number;
  };
  manifest: Meta;
}

export type MockStrategy = "market" | "model" | "blend";

export interface MockPick {
  pick: number;
  round: number;
  team: string;
  via: string | null;
  athlete_id: number;
  name: string;
  school: string;
  pos_group: string;
  class_year: number;
  height_in: number | null;
  rank: number;
  market_rank: number;
  ev: number;
  p_rotation_plus: number;
  p_starter_plus: number;
  fit: number;
  fills: string[];
  skill_scoring?: number;
  skill_shooting?: number;
  skill_playmaking?: number;
  skill_rebounding?: number;
  skill_rim_protection?: number;
  skill_perimeter_defense?: number;
  skill_size?: number;
}

export interface MockResult {
  rounds: number;
  strategy: MockStrategy;
  fit_weight: number;
  lottery: "projected" | "random";
  seed: number | null;
  lottery_top4: string[] | null;
  picks: MockPick[];
}
