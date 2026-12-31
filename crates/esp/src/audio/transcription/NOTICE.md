# Notices for the Parakeet TDT port

The files in this directory are ported from bunsen
(https://github.com/zspacelabs/bunsen, commit d6ce5ea), which is MIT OR
Apache-2.0 and is taken here under MIT, and were changed for this crate. Its
notice follows. The layer names and the reference outputs the tests compare
with are those of `ParakeetForTDT` in huggingface/transformers (Apache-2.0),
which was run and read; no code was copied from it.

No model weights are part of this code. NVIDIA publishes
`parakeet-tdt-0.6b-v3` under CC-BY-4.0
(https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3). The person running this
code fetches it, and whoever redistributes the weights, or a changed copy of
them, credits NVIDIA, links the license and says what was changed.

```text
bunsen

MIT License

Copyright (c) 2025 Crutcher Dunnavant & Bunsen Contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
