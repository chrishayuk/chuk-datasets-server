// Quick one-off: compare v11-core's encode() against the legacy sentencepiece
// output for the same sample strings, to confirm the phase-1/phase-3 mismatch
// traces to tokenizer-family divergence, not the RNG port.
use v11_core::{Tokenizer, BOS_ID};

fn main() {
    let home = std::env::var("HOME").unwrap();
    let path = format!("{home}/chris-source/v-tokenizers/v11/artifacts/v11.vocab.bin");
    let tok = Tokenizer::from_file(&path).unwrap();

    let samples = [
        "Once upon a time, there was a little girl named Lily.",
        "The sun was shining and the birds were singing happily.",
        "Tom and Sam went to the park to play with their dog.",
    ];
    for s in samples {
        let mut ids = tok.encode(s);
        ids.truncate(511);
        let mut with_bos = vec![BOS_ID];
        with_bos.extend(ids);
        println!("{} {:?}", with_bos.len(), &with_bos[..12.min(with_bos.len())]);
    }
}
