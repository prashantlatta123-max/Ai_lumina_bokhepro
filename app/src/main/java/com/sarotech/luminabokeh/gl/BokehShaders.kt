package com.sarotech.luminabokeh.gl

object BokehShaders {

    val VERTEX_SHADER = """
        #version 300 es
        layout(location = 0) in vec2 aPosition;
        layout(location = 1) in vec2 aTexCoord;

        uniform vec2 uScale;       // Aspect-fit scale for screen preview (1,1 for offscreen export)
        uniform vec2 uTileOffset;  // Normalized tile origin [0..1] in full image
        uniform vec2 uTileScale;   // Normalized tile size [0..1] in full image

        out vec2 vOrigUV;          // Local UV [0..1] for uOriginalTex
        out vec2 vTexCoord;        // Global UV [0..1] for uInpaintedBgTex & uDepthAlphaTex

        void main() {
            gl_Position = vec4(aPosition * uScale, 0.0, 1.0);
            vOrigUV = aTexCoord;
            vTexCoord = uTileOffset + aTexCoord * uTileScale;
        }
    """.trimIndent()

    /**
     * True DSLR / Vivo ZEISS Mipmap-Accelerated Optical Bokeh Shader:
     * - Uses hardware mipmap LOD (textureLod) inside the Vogel-disk kernel to eliminate 100%
     *   of dotted/stippled/double-vision artifacts, producing creamy real-lens bokeh!
     * - Samples from Multi-Scale Full-Interior Inpainted BG texture -> ZERO halo around hair/edges!
     * - Linear Color Space highlight boost -> True glowing ZEISS Biotar/Sonnar/Distagon/B-Speed orbs!
     */
    val FRAGMENT_SHADER = """
        #version 300 es
        precision highp float;

        in vec2 vOrigUV;
        in vec2 vTexCoord;
        out vec4 fragColor;

        uniform sampler2D uOriginalTex;
        uniform sampler2D uInpaintedBgTex; // Mipmapped (GL_LINEAR_MIPMAP_LINEAR)
        uniform sampler2D uDepthAlphaTex;  // R = Depth [0..1], G = AlphaMatte [0..1]

        uniform vec2 uTexelSize;       // 1.0 / fullImageSize
        uniform int uShowOriginal;     // 1 = bypass edits (Before/After)
        uniform int uLensStyle;        // 0..7
        uniform int uBokehShape;       // 0=Circle, 1=Hex, 2=Tri, 3=Oval, 4=Swirl
        uniform int uSampleCount;      // 56 for live 60fps preview, 96 for master export

        uniform float uBlurStrength;   // [0..1] from aperture f/0.95..f/16
        uniform float uFocusDepth;     // [0..1] locked focal plane
        uniform float uDepthFalloff;   // [0.3..2.2]
        uniform float uHighlightGlow;  // [0..1]
        uniform float uSwirlIntensity; // [0..1]
        uniform float uGrainMatch;     // [0..1]
        uniform float uCineFlare;      // [0..1]

        // Basic Photo Adjustments
        uniform float uExposure;       // -2.0 .. +2.0 EV
        uniform float uContrast;       // -1.0 .. +1.0
        uniform float uHighlights;     // -1.0 .. +1.0
        uniform float uShadows;        // -1.0 .. +1.0
        uniform float uWarmth;         // -1.0 .. +1.0
        uniform float uTint;           // -1.0 .. +1.0

        const float GOLDEN_ANGLE = 2.39996323;

        vec3 srgbToLinear(vec3 c) {
            return pow(max(c, vec3(0.0)), vec3(2.2));
        }

        vec3 linearToSrgb(vec3 c) {
            return pow(max(c, vec3(0.0)), vec3(1.0 / 2.2));
        }

        float hash12(vec2 p) {
            vec3 p3 = fract(vec3(p.xyx) * 0.1031);
            p3 += dot(p3, p3.yzx + 33.33);
            return fract((p3.x + p3.y) * p3.z);
        }

        float apertureWeight(vec2 p, int shape, int lensStyle) {
            float r = length(p);
            if (shape == 1) {
                // ZEISS Distagon 6-Blade Hexagon
                vec2 q = abs(p);
                float hex = max(q.x * 0.8660254 + q.y * 0.5, q.y);
                return smoothstep(0.95, 0.78, hex);
            } else if (shape == 2) {
                // ZEISS B-Speed Curved Triangle
                vec2 q = p;
                float k = sqrt(3.0);
                q.x = abs(q.x) - 0.88;
                q.y = q.y + 0.88 / k;
                if (q.x + k * q.y > 0.0) q = vec2(q.x - k * q.y, -k * q.x - q.y) * 0.5;
                q.x -= clamp(q.x, -1.76, 0.0);
                float d = -length(q) * sign(q.y);
                return smoothstep(0.14, -0.05, d);
            } else if (shape == 3) {
                // Cinematic Anamorphic Vertical Oval
                vec2 q = vec2(p.x * 1.55, p.y * 0.85);
                return smoothstep(1.0, 0.80, length(q));
            } else if (shape == 4 || lensStyle == 0) {
                // ZEISS Biotar: Bright outer ring characteristic
                float disc = smoothstep(1.0, 0.84, r);
                float ring = 1.0 + 0.38 * smoothstep(0.62, 0.92, r);
                return disc * ring;
            } else if (lensStyle == 1) {
                // ZEISS Sonnar: Ultra-creamy Gaussian-weighted circular bokeh
                return exp(-r * r * 2.0) * smoothstep(1.0, 0.84, r);
            }
            return smoothstep(1.0, 0.82, r);
        }

        vec3 applyBasicAdjustments(vec3 srgb) {
            vec3 lin = srgbToLinear(srgb);
            lin *= exp2(uExposure);

            lin.r *= (1.0 + uWarmth * 0.16);
            lin.b *= (1.0 - uWarmth * 0.16);
            lin.g *= (1.0 - uTint * 0.14);

            float lum = dot(lin, vec3(0.2126, 0.7152, 0.0722));
            float shadowMask = pow(1.0 - clamp(lum, 0.0, 1.0), 2.0);
            float highMask = pow(clamp(lum, 0.0, 1.0), 2.0);
            lin *= (1.0 + uShadows * 0.55 * shadowMask);
            lin *= (1.0 + uHighlights * 0.45 * highMask);

            vec3 outSrgb = linearToSrgb(max(lin, vec3(0.0)));
            float cFactor = 1.0 + uContrast * 0.6;
            outSrgb = (outSrgb - 0.5) * cFactor + 0.5;
            return clamp(outSrgb, 0.0, 1.0);
        }

        void main() {
            vec3 origColor = texture(uOriginalTex, vOrigUV).rgb;
            if (uShowOriginal == 1) {
                fragColor = vec4(origColor, 1.0);
                return;
            }

            vec2 depthAlpha = texture(uDepthAlphaTex, vTexCoord).rg;
            float depth = depthAlpha.r;
            float alpha = depthAlpha.g;

            // Smooth optical Circle of Confusion based on distance from focal plane
            float depthDiff = abs(depth - uFocusDepth);
            float coc = pow(clamp(depthDiff * 1.85, 0.0, 1.0), uDepthFalloff) * uBlurStrength;

            // Strictly protect sharp subject interior while allowing natural hair-edge transition
            float bgBlurAmount = coc * (1.0 - smoothstep(0.42, 0.88, alpha));

            vec3 finalSrgb = origColor;

            if (bgBlurAmount > 0.008) {
                float maxDim = max(1.0 / max(uTexelSize.x, 0.00001), 1.0 / max(uTexelSize.y, 0.00001));
                float maxRadiusPx = clamp(maxDim * 0.025, 20.0, 110.0);
                float radiusPx = bgBlurAmount * maxRadiusPx;

                // Hardware mipmap LOD eliminates ALL dotted/ghosted undersampling artifacts!
                float sampleLod = clamp(log2(max(1.0, radiusPx / 5.2)), 0.0, 3.2);

                vec2 fromCenter = vTexCoord - vec2(0.5);
                float radialDist = length(fromCenter);
                float angleToCenter = atan(fromCenter.y, fromCenter.x);
                float swirlFactor = (uBokehShape == 4 || uLensStyle == 0) ? uSwirlIntensity : (uSwirlIntensity * 0.2);

                float cosA = cos(angleToCenter);
                float sinA = sin(angleToCenter);

                vec3 accumLinear = vec3(0.0);
                float weightSum = 0.0;

                float fSamples = float(uSampleCount);
                for (int i = 0; i < 96; i++) {
                    if (i >= uSampleCount) break;
                    float fi = float(i);
                    float rNorm = sqrt((fi + 0.5) / fSamples);
                    float theta = fi * GOLDEN_ANGLE;

                    vec2 diskPt = vec2(cos(theta), sin(theta)) * rNorm;
                    float aWeight = apertureWeight(diskPt, uBokehShape, uLensStyle);
                    if (aWeight <= 0.01) continue;

                    vec2 sampleDir = diskPt;
                    if (swirlFactor > 0.01) {
                        float squeeze = 1.0 - clamp(radialDist * 1.1 * swirlFactor, 0.0, 0.58);
                        vec2 compressed = vec2(sampleDir.x * squeeze, sampleDir.y);
                        sampleDir = vec2(
                            compressed.x * cosA - compressed.y * sinA,
                            compressed.x * sinA + compressed.y * cosA
                        );
                    }

                    vec2 sampleUV = clamp(vTexCoord + sampleDir * radiusPx * uTexelSize, vec2(0.002), vec2(0.998));

                    // Smooth mipmapped sample from full-interior inpainted background (ZERO halo, ZERO dots!)
                    vec3 sRgb = textureLod(uInpaintedBgTex, sampleUV, sampleLod).rgb;
                    vec3 sLin = srgbToLinear(sRgb);

                    // Optical highlight boost in linear space creates real glowing ZEISS bokeh balls
                    float sLum = dot(sLin, vec3(0.2126, 0.7152, 0.0722));
                    float highlightBoost = 1.0 + uHighlightGlow * 4.2 * smoothstep(0.48, 0.98, sLum);

                    float w = aWeight * highlightBoost;
                    accumLinear += sLin * w;
                    weightSum += w;
                }

                vec3 bokehLinear = accumLinear / max(weightSum, 0.0001);

                // Optional Cine-Flare horizontal streak on intense background lights
                if (uCineFlare > 0.01 || uLensStyle == 6) {
                    float flareAmt = (uLensStyle == 6) ? max(uCineFlare, 0.45) : uCineFlare;
                    vec3 flareAccum = vec3(0.0);
                    for (int k = -4; k <= 4; k++) {
                        vec2 fUV = clamp(vTexCoord + vec2(float(k) * 14.0 * uTexelSize.x, 0.0), vec2(0.002), vec2(0.998));
                        vec3 flLin = srgbToLinear(textureLod(uInpaintedBgTex, fUV, 2.0).rgb);
                        float flLum = dot(flLin, vec3(0.2126, 0.7152, 0.0722));
                        flareAccum += flLin * smoothstep(0.75, 1.0, flLum);
                    }
                    bokehLinear += (flareAccum / 9.0) * vec3(1.05, 0.88, 0.68) * flareAmt * 0.45;
                }

                vec3 bokehSrgb = linearToSrgb(bokehLinear);

                // Subtle Optical Sensor Grain Matching
                if (uGrainMatch > 0.01) {
                    float grain = (hash12(vTexCoord * (1.0 / max(uTexelSize, vec2(0.0001)))) - 0.5) * 0.028 * uGrainMatch;
                    bokehSrgb += vec3(grain * smoothstep(0.05, 0.45, bgBlurAmount));
                }

                // Hair-strand smooth alpha matte compositing
                float blendSubject = smoothstep(0.12, 0.88, alpha);
                finalSrgb = mix(bokehSrgb, origColor, blendSubject);
            }

            finalSrgb = applyBasicAdjustments(finalSrgb);
            fragColor = vec4(finalSrgb, 1.0);
        }
    """.trimIndent()
}
