// Player names stay clean: the site is public. obscenity covers leetspeak and repeated letters; collapse() also
// joins runs of single characters ("f u c k", "s.h.i.t") without gluing real words together ("Anna Lee").
// ponytail: mixed runs ("f u ck") slip through; delete those by hand, or check a fully stripped copy if they show up.
import { RegExpMatcher, TextCensor, asteriskCensorStrategy, englishDataset, englishRecommendedTransformers } from "obscenity";

const matcher = new RegExpMatcher({ ...englishDataset.build(), ...englishRecommendedTransformers });
const collapse = (name) =>
  name
    .split(/[^\p{L}\p{N}@$!|]+/u)
    .filter(Boolean)
    .reduce((s, t, i, a) => s + (i && !(t.length === 1 && a[i - 1].length === 1) ? " " : "") + t, "");

export const unsafeName = (name) => matcher.hasMatch(name) || matcher.hasMatch(collapse(name));

// Typed table messages: the same word list, but the words are starred out and the rest goes through.
// ponytail: spaced-out letters ("f u c k") are not masked here; Mute and Report cover what slips through.
const censor = new TextCensor().setStrategy(asteriskCensorStrategy());
export const maskText = (text) => censor.applyTo(text, matcher.getAllMatches(text));
