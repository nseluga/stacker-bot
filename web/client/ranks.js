// Ranks: a name for a rating band, shown on the leaderboard and profiles. Pure and shared (tests import it too).
// Bronze < 950 ≤ Silver < 1050 ≤ Gold < 1150 ≤ Platinum < 1300 ≤ Diamond < 1500 ≤ Master. Each tier but Master
// splits into equal thirds, III (lowest) to I; Bronze's thirds run from 850 and everything under is Bronze III.
// Everyone starts at 1000, the middle of Silver II.
export const RANKS = [["Bronze", 850], ["Silver", 950], ["Gold", 1050], ["Platinum", 1150], ["Diamond", 1300], ["Master", 1500]]; // [tier, lowest rating]
export const RANK_MIN_MATCHES = 5; // the same 5 as the leaderboard's default filter (server BOARD_MIN_MATCHES)

// "Unranked" below RANK_MIN_MATCHES rated matches, else { tier, div, name }; div is null for Master.
export function rankOf(rating, matches) {
  if (!(matches >= RANK_MIN_MATCHES) || typeof rating !== "number") return "Unranked";
  const t = Math.max(0, RANKS.findLastIndex(([, lo]) => rating >= lo));
  const [tier, lo] = RANKS[t];
  if (t === RANKS.length - 1) return { tier, div: null, name: tier };
  const third = Math.min(2, Math.max(0, Math.floor(((rating - lo) * 3) / (RANKS[t + 1][1] - lo))));
  const div = ["III", "II", "I"][third];
  return { tier, div, name: `${tier} ${div}` };
}
