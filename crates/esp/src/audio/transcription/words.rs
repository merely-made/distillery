use super::transducer::Emission;
use super::vocabulary::{Vocabulary, WORD_MARK};

#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    pub text: String,
    pub start: f64,
    pub end: f64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Transcript {
    pub text: String,
    pub words: Vec<Word>,
}

impl Transcript {
    pub(super) fn new(
        emissions: &[Emission],
        vocabulary: &Vocabulary,
        frame_seconds: f64,
        duration: f64,
    ) -> Self {
        let mut words: Vec<Word> = Vec::new();
        for emission in emissions {
            let Some(piece) = vocabulary.spoken(emission.token) else {
                continue;
            };
            let start = emission.frame as f64 * frame_seconds;
            let end = (emission.frame + emission.duration.max(1)) as f64 * frame_seconds;
            let text = piece.replace(WORD_MARK, " ");
            match words.last_mut() {
                Some(word) if !piece.starts_with(WORD_MARK) => {
                    word.text.push_str(&text);
                    word.end = end;
                },
                _ => words.push(Word { text, start, end }),
            }
        }
        for word in &mut words {
            word.text = word.text.trim().to_owned();
        }
        words.retain(|word| !word.text.is_empty());
        let mut limit = duration;
        for word in words.iter_mut().rev() {
            word.start = word.start.min(limit);
            word.end = word.end.min(limit);
            limit = word.start;
        }
        let text = words
            .iter()
            .map(|word| word.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        Self { text, words }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn transcript(emissions: &[(usize, usize, usize)], duration: f64) -> Transcript {
        let pieces = ["<unk>", "▁the", "▁mo", "on", ".", "▁why", "▁"];
        let emissions: Vec<Emission> = emissions
            .iter()
            .map(|(token, frame, duration)| Emission {
                token: *token,
                frame: *frame,
                duration: *duration,
            })
            .collect();
        let vocabulary = Vocabulary::new(pieces.map(String::from).to_vec());
        Transcript::new(&emissions, &vocabulary, 0.5, duration)
    }

    fn word(text: &str, start: f64, end: f64) -> Word {
        Word {
            text: text.into(),
            start,
            end,
        }
    }

    #[test]
    fn pieces_join_into_timed_words() {
        let got = transcript(
            &[
                (1, 3, 2),
                (0, 4, 1),
                (2, 5, 1),
                (3, 6, 0),
                (4, 6, 2),
                (5, 10, 4),
            ],
            20.0,
        );
        assert_eq!(got.text, "the moon. why");
        assert_eq!(
            got.words,
            [
                word("the", 1.5, 2.5),
                word("moon.", 2.5, 4.0),
                word("why", 5.0, 7.0),
            ]
        );
    }

    #[test]
    fn a_word_ends_by_the_next_word_and_by_the_end_of_the_audio() {
        let got = transcript(&[(1, 2, 4), (5, 3, 4)], 2.75);
        assert_eq!(got.words, [word("the", 1.0, 1.5), word("why", 1.5, 2.75)]);
    }

    #[test]
    fn a_lone_mark_opens_the_word_after_it() {
        let got = transcript(&[(6, 1, 1), (3, 2, 1), (6, 4, 1)], 9.0);
        assert_eq!(got.words, [word("on", 0.5, 1.5)]);
        assert_eq!(transcript(&[], 1.0), Transcript::default());
    }
}
