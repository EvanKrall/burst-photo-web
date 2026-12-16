# Third-party notices

This project — Burst Photo Web — is a derivative work of **Burst Photo**
(martin-marek/hdr-plus-swift, GNU GPL v3) and is therefore distributed under
the **GNU General Public License, version 3**; see the `LICENSE` file. The
components below are incorporated or ported into this project, each under its
own terms. Per-component license texts are reproduced at the bottom of this
file.

---

## Burst Photo

- **Upstream:** <https://github.com/martin-marek/hdr-plus-swift> (Swift/Metal)
- **License:** GNU General Public License v3.0 (`LICENSE` file, applies to this
  whole project)
- **Copyright:** Copyright © Martin Marek and Burst Photo contributors
- **Used as:** the primary upstream. The align/merge pipeline (spatial
  "Fast" and frequency-domain "Higher quality" merges), texture processing,
  and the alignment inspector are ports of Burst Photo's Metal kernels and
  Swift views, restructured for WebGPU/DOM (`src/kernels.js`,
  `src/pipeline.js`, `src/merge_frequency.js`, `src/inspect.js`,
  `src/inspector.js`, `src/viz.js`).
- **Changes:** translation from Swift/Metal to JavaScript/WGSL; buffer-based
  GPU data layout; clamp-instead-of-zero border reads; code reorganization
  (see per-kernel source citations in `src/kernels.js`).

## LK-Reloaded Super-Resolution (RawLens burst super-resolution)

- **Upstream:** <https://github.com/matthew777777/LK-Reloaded-Super-Resolution>
  (Vulkan GLSL compute shaders)
- **License:** Apache License 2.0
- **Copyright:** Copyright 2026 The RawLens Authors (see upstream `NOTICE`:
  "RawLens burst super-resolution / Copyright 2026 The RawLens Authors /
  Licensed under the Apache License, Version 2.0. / The copyright owner
  authorized Apache-2.0 relicensing on 2026-11-11.")
- **Used as:** the reference implementation for the LK-Reloaded merge — the
  `lk_*` WGSL kernels in `src/kernels.js` and the CPU-side host in
  `src/merge_lkreloaded.js`/`src/lkr_host.js` are ports of the upstream
  `src/main/cpp/shaders/*.comp` kernels and solver loop (Lucas-Kanade
  Reloaded, Lecouat, Ponce & Mairal, ICCV 2021; non-learned sliding-DCT prior).
- **Changes (Apache-2.0 §4(b)):** ported from Vulkan GLSL to WGSL; int32
  fixed-point atomicAdd adjoint kept, accumulator layout adapted to storage
  buffers; solve-tile scheduling, Bayer CFA handling, strip-tiled output
  accumulation, and the coarse-seed path (grid→affine/field seeding) are
  additions/restructures for this codebase; bug fixes found during porting.

## flashraw

- **Upstream:** <https://github.com/ybouane/flashraw>
- **License:** Dual-licensed under the MIT License or Apache License 2.0, at
  your option (both texts are shipped in the npm package and reproduced below).
- **Copyright:** Copyright © 2026 Yassine Bouanane and FlashRaw contributors
- **Used as:** RAW/DNG decoding to Bayer mosaic pixels (WASM), via
  `vendor/flashraw/dist/` (materialized from the `flashraw` npm package by
  `scripts/vendor.mjs`).

## @cornerstonejs/codec-libjxl (JPEG XL encoder via libjxl)

- **Upstream:** <https://github.com/cornerstonejs/codecs>
  (packages/libjxl), MIT License, © 2019 Open Health Imaging Foundation
- **libjxl:** <https://github.com/libjxl/libjxl>, BSD 3-Clause "New" or
  "Revised" License, © the JPEG XL Project Authors
- **Used as:** the WASM libjxl encoder behind the lossy JPEG XL linear-DNG
  option (DNG 1.7 Compression 52546, src/jxl.js) — each raw tile is encoded as
  an independent JXL codestream at a distance scaled to the white level. The
  encoder glue and `.wasm` are vendored as `vendor/libjxl/` (materialized from
  the `@cornerstonejs/codec-libjxl` npm package by `scripts/vendor.mjs`); the
  package's decoder half is not shipped — flashraw decodes JPEG XL DNGs. Both
  license texts are reproduced below (MIT; BSD 3-Clause).

## ExifTool (embedded via @uswriting/exiftool + zeroperl)

- **ExifTool:** <https://exiftool.org>
  - Copyright © 2003–2026, Phil Harvey
  - License: same terms as Perl itself — GNU General Public License v1 or
    later, or the Artistic License, at your option. Upstream header:
    "This library is free software; you can redistribute it and/or modify it
    under the same terms as Perl itself."
  - Used as: metadata read/write for the DNG writer; the upstream Perl script
    and libraries are embedded in compiled form inside
    `vendor/exiftool/zeroperl.wasm` (as shipped by the packages below; this
    repository contains no modified ExifTool source).
- **@uswriting/exiftool** (Apache License 2.0, © 6over3):
  <https://github.com/6over3/exiftool> — JS wrapper that runs the embedded
  ExifTool under zeroperl; vendored as `vendor/exiftool/exiftool.js` (with the
  `@6over3/zeroperl-ts` bare specifier rewritten to a relative path — the only
  local change, made by `scripts/vendor.mjs`).
- **zeroperl** (`@6over3/zeroperl-ts`, Apache License 2.0, © 6over3):
  <https://github.com/6over3/zeroperl> — WebAssembly Perl interpreter;
  vendored as `vendor/exiftool/zeroperl.js` + `zeroperl.wasm`.

## SlimSAM subject segmentation (runtime-downloaded)

- **SlimSAM-77 model weights** — `Xenova/slimsam-77-uniform` (ONNX conversion of
  `nielsr/slimsam-77-uniform`), Apache License 2.0:
  <https://huggingface.co/Xenova/slimsam-77-uniform>. Downloaded from the
  Hugging Face hub on first use (≈14 MB quantized / ≈21 MB fp16 encoder+decoder),
  cached in the browser; not shipped in this repository. Used in
  `src/segment.js` to segment the subject at the autofocus point for
  reference-frame sharpness ranking.
- **@huggingface/transformers** (Apache License 2.0): the JavaScript inference
  library that loads and runs the model above; loaded at runtime from the
  jsDelivr CDN (pinned at 3.3.3), never vendored.
- **ONNX Runtime** (MIT License, © Microsoft Corporation): the WASM/WebGPU
  execution backend fetched as part of transformers.js.

## Depth Anything V3 (runtime-downloaded, optional)

Used only when the "Depth-edge prior (Depth Anything v3)" setting is on,
to fuse depth-gradient edges into the semantic edge map of the
`pyramid+edgePrior` aligner (`src/depth.js`).

- **Depth Anything V3 Small model** (ByteDance Seed; Apache License 2.0):
  <https://github.com/ByteDance-Seed/Depth-Anything-3> — Lin et al.,
  "Depth Anything 3: Recovering the Visual Space from Any Views"
  (arXiv:2511.10647). Only the Small checkpoint is used (the larger
  checkpoints carry non-commercial terms in the upstream family).
- **ONNX exports** — `en970/depth-anything-v3-small-onnx` (Apache License
  2.0, inherited from the base model; int8-quantized 28.9 MB export
  produced for the browser, plus the fp16 export):
  <https://huggingface.co/en970/depth-anything-v3-small-onnx>. Downloaded
  from the Hugging Face hub on first use, cached in the browser; not
  shipped in this repository.
- **ONNX Runtime Web** (MIT License, © Microsoft Corporation): loaded
  directly from the jsDelivr CDN (pinned at 1.22.0) in `src/depth.js` —
  WebGPU execution provider first, WASM fallback.
- **en970/depth-realtime** (MIT License, © 2026 Enes Öz) —
  <https://github.com/en970/depth-realtime>: reference-only consulted for
  the in-browser preprocessing/runtime approach (ImageNet normalization,
  multiple-of-14 inputs, WebGPU-then-WASM fallback order); no code from
  it is incorporated (`src/depth.js` is written against the measured
  ONNX graph contract).

## Lucide icons

- **Lucide** (ISC License, © Lucide Icons and Contributors):
  <https://lucide.dev> — five SVG glyphs (`square-dashed`, `lasso`,
  `wand-sparkles`, `paintbrush`, `eraser`, from `lucide-static` v1.89.0)
  inlined in `index.html` for the inspector subject-tools toolbar.
  None of the five glyphs used here is among Lucide's Feather-derived
  icons (listed on the Lucide license page), so only the ISC terms
  below apply.

## Development-only dependencies

- **puppeteer-core** (Apache-2.0, © the Puppeteer contributors) — used by
  the browser test harnesses in `test/` only; not distributed with the app.

## Reference-only implementations (no code incorporated)

Consulted while writing the Wronski 2019 super-resolution kernels, to
disambiguate the paper (the kernels themselves are written from the paper +
its supplemental parameters; no code from either repository is copied):

- **kunzmi/ImageStackAlignator** — GNU GPL v3,
  <https://github.com/kunzmi/ImageStackAlignator>
- **Jamy-L/Handheld-Multi-Frame-Super-Resolution** — MIT License,
  <https://github.com/Jamy-L/Handheld-Multi-Frame-Super-Resolution>

---

# License texts

## Apache License 2.0

Applies to: LK-Reloaded Super-Resolution, @uswriting/exiftool, zeroperl
(@6over3/zeroperl-ts), puppeteer-core, @huggingface/transformers, the
SlimSAM-77 model weights (`Xenova/slimsam-77-uniform`), the Depth Anything
V3 Small model weights and the `en970/depth-anything-v3-small-onnx`
exports, and the Apache-2.0 option of flashraw.


                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.

---

## MIT License

Applies to: the MIT option of flashraw, ONNX Runtime (© Microsoft
Corporation; fetched at runtime as part of @huggingface/transformers and,
for `src/depth.js`, directly from the jsDelivr CDN), and
en970/depth-realtime (© 2026 Enes Öz; reference-only, no code incorporated).

MIT License

Copyright (c) 2026 Yassine Bouanane and FlashRaw contributors
Copyright (c) Microsoft Corporation (ONNX Runtime)
Copyright (c) 2026 Enes Öz (depth-realtime; reference only)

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

---

## ISC License

Applies to: Lucide icons (see “Lucide icons” above).

ISC License

Copyright (c) 2026 Lucide Icons and Contributors

Permission to use, copy, modify, and/or distribute this software for any
purpose with or without fee is hereby granted, provided that the above
copyright notice and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.

---

## BSD 3-Clause "New" or "Revised" License

Applies to: libjxl inside @cornerstonejs/codec-libjxl (see
“@cornerstonejs/codec-libjxl” above). The MIT License text above also applies
to the @cornerstonejs/codec-libjxl wrapper (packages/libjxl).

Copyright (c) the JPEG XL Project Authors. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
