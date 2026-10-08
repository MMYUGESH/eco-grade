import { useState, type ReactNode } from 'react'
import {
  ArrowDown,
  ArrowRight,
  Brain,
  ChevronDown,
  ChevronUp,
  Cookie,
  Cpu,
  FileText,
  GitBranch,
  Globe,
  Layers,
  Leaf,
  Lightbulb,
  Package,
  Scale,
  Sparkles,
  Target,
  TrendingUp,
  Zap,
} from 'lucide-react'
import type { V3ComparisonSummary } from '../lib/api'
import { LabseCoralFlowchart } from './LabseCoralFlowchart'
import { Badge, Card, CardContent } from './ui/primitives'

type SimpleStep = {
  step: number
  title: string
  icon: ReactNode
  color: string
  input: string
  does: string
  output: string
  example?: string
}

type SmartTrick = {
  name: string
  usedInStep: string
  plain: string
  result: string
  featured?: boolean
  problem?: string
  howItWorks?: string
  analogy?: string
  beforeAfter?: { before: string; after: string }
}

type AlgorithmTechnique = {
  name: string
  plainName: string
  usedInStep: number
  stepLabel: string
  whatItIs: string
  howItIntegrates: string
  connectsTo: string
  icon: ReactNode
  color: string
}

const SIMPLE_FLOW: SimpleStep[] = [
  {
    step: 1,
    title: 'You give us product info',
    icon: <Cookie className="h-6 w-6" />,
    color: 'from-slate-500 to-slate-600',
    input: 'Ingredients list, packaging, category, labels, nutrition',
    does: 'This is everything a shopper or retailer would know about the product — like reading the back of a food package.',
    output: 'Raw product text + numbers ready for the AI',
    example: '"sugar, palm oil, hazelnuts…" + "glass jar" + calories per 100g',
  },
  {
    step: 2,
    title: 'Step 1 — Guess the food type',
    icon: <Brain className="h-6 w-6" />,
    color: 'from-violet-500 to-purple-600',
    input: 'Ingredients + packaging text',
    does: 'A first AI reads the text and asks: "What kind of food is this?" — chocolate? cheese? juice? It picks from 30 common food groups used in environmental databases.',
    output: 'A soft "food category score" (30 hints about what the product is)',
    example: 'Nutella-like spread → high chance of "chocolate spreads" cluster',
  },
  {
    step: 3,
    title: 'Step 2a — Read the ingredients smartly',
    icon: <Globe className="h-6 w-6" />,
    color: 'from-cyan-500 to-teal-500',
    input: 'Ingredient list (important words moved to the front)',
    does: 'A second AI (LaBSE) reads the recipe in two ways: (1) the whole list as one sentence, and (2) each ingredient separately — then keeps the strongest signal from items like palm oil or beef so they are not hidden in a long list.',
    output: 'A rich "meaning vector" that captures what the product is made of',
    example: 'Palm oil in a 30-item list still counts — we don\'t let filler ingredients drown it out',
  },
  {
    step: 4,
    title: 'Step 2b — Add packaging & nutrition facts',
    icon: <Package className="h-6 w-6" />,
    color: 'from-amber-500 to-orange-500',
    input: 'Packaging type, category, labels, nutrition numbers, ingredient count',
    does: 'The model also looks at structured facts: Is it plastic or glass? How many ingredients? How much sugar? Same recipe in glass vs plastic can get different eco-grades — this block catches that.',
    output: '228 structured "fact flags" alongside the text understanding',
    example: 'Identical cookies in cardboard (better) vs plastic tray (worse)',
  },
  {
    step: 5,
    title: 'Step 2c — Combine everything & predict grade',
    icon: <Scale className="h-6 w-6" />,
    color: 'from-emerald-500 to-green-600',
    input: 'Food category hints + ingredient meaning + packaging/nutrition facts',
    does: 'All signals are merged and fed to a neural network trained to predict Eco-Score grades A through E. It knows A is "better than" B, B better than C, etc. — so confusing A with B is treated as a small mistake, not the same as confusing A with E.',
    output: 'Grade (A–E) + confidence % + explanation of why',
    example: 'Output: Grade D, 78% confidence, driven by palm oil + plastic packaging',
  },
  {
    step: 6,
    title: 'You get Eco-Score + explanations',
    icon: <Leaf className="h-6 w-6" />,
    color: 'from-green-500 to-emerald-600',
    input: 'Final prediction',
    does: 'The dashboard shows the grade, how sure the model is, which ingredients hurt the score, and what packaging change might help.',
    output: 'Live Eco-Score prediction with XAI (explainable AI)',
    example: 'Try removing palm oil → see grade improve in the Predict tab',
  },
]

const SIMPLE_TRICKS: SmartTrick[] = [
  {
    name: 'Important ingredients first',
    usedInStep: 'Step 2a (before LaBSE reads text)',
    featured: true,
    problem:
      'EU labels can list 30+ ingredients. AI text readers have a limited "attention window" — like only reading the first page of a long document. Palm oil buried at position 18 might never get noticed.',
    plain:
      'Before LaBSE reads anything, we reorder the list: palm oil, beef, cocoa, cheese, etc. jump to the front. We also cap the list (~32 items / 420 characters) so the model always sees the most important parts.',
    howItWorks:
      'Each ingredient gets an "impact score" based on eco-relevant keywords (palm, beef, cocoa…). Highest scores go first. The reordered list is what LaBSE reads as one sentence.',
    analogy:
      'Like highlighting the 5 most important lines in red at the top of a report — even if the auditor only skims, they won\'t miss the bad stuff.',
    beforeAfter: {
      before: 'water, sugar, flour, salt, emulsifier, … (18 more) …, palm oil, vanilla',
      after: 'palm oil, sugar, flour, water, salt, emulsifier, vanilla, …',
    },
    result: 'Makes sure high-impact ingredients are in the "first page" LaBSE actually reads',
  },
  {
    name: 'Each ingredient checked separately',
    usedInStep: 'Step 2a (parallel path alongside sentence reading)',
    featured: true,
    problem:
      'Reading the whole list as one sentence averages everything together. "Water, sugar, flour, palm oil, salt" blends into a mild overall meaning — palm oil\'s strong eco signal gets diluted by harmless fillers.',
    plain:
      'We also encode every ingredient one-by-one with LaBSE, then take the "loudest" signal (max-pool). If palm oil screams "bad for environment" and water whispers "neutral", we keep palm oil\'s voice.',
    howItWorks:
      'Path A: read compact list as one sentence → 768 numbers (overall recipe vibe). Path B: encode each ingredient separately → pick the strongest 768 numbers (worst offender). Both paths are glued together before the final grade predictor.',
    analogy:
      'Path A = reading the whole recipe summary. Path B = interviewing each ingredient and asking "which one is worst for the planet?" — then keeping only the strongest answer.',
    beforeAfter: {
      before: 'Sentence-only: "mostly bakery product" (palm oil signal washed out)',
      after: 'Hybrid: sentence vibe + separate palm-oil alarm → grade drops correctly',
    },
    result: '+1.08 pp adjacent accuracy vs sentence-only LaBSE (90.74% → 91.82%)',
  },
  {
    name: 'Soft food-category hints (not hard labels)',
    usedInStep: 'Step 1 → fed into Step 2c',
    plain:
      'Stage 1 doesn\'t say "this IS chocolate" with 100% certainty. It gives 30 probability scores (e.g. 70% chocolate spread, 20% snack). Stage 2 uses these soft hints as extra context.',
    result: 'Stage 1 cluster accuracy 94.3% — gives Stage 2 a strong food-type prior',
  },
  {
    name: 'Packaging & nutrition as structured flags',
    usedInStep: 'Step 2b → fed into Step 2c',
    plain:
      'Glass, plastic, cardboard, organic labels, and nutrition numbers are turned into 228 on/off + number flags — not guessed from text alone.',
    result: 'Resolves ~16% of rows where same recipe differs only by packaging',
  },
  {
    name: 'Grades are ordered (CORAL loss)',
    usedInStep: 'Step 2c (final predictor training)',
    plain:
      'The model learns A > B > C > D > E as a ladder, not five random categories. Predicting B when truth is C is a small error; predicting A when truth is E is a big error.',
    result: '91.82% predictions within one grade of truth',
  },
  {
    name: 'Dual head blend (CORAL + softmax)',
    usedInStep: 'Step 2c (final prediction)',
    plain:
      'Two small "heads" vote on the grade: one respects order (CORAL, 45%), one picks the sharpest single grade (softmax, 55%). Blended together for stable + confident output.',
    result: 'Sharper peak confidence without breaking grade ordering',
  },
  {
    name: 'Ingredient count signal',
    usedInStep: 'Step 2b → fed into Step 2c',
    plain:
      'We count how many distinct ingredients are in the list (z-score normalized). More ingredients often = more processed = often worse eco-score.',
    result: 'Helps separate simple foods (milk, salt) from ultra-processed ones',
  },
  {
    name: 'Nutrition z-scores',
    usedInStep: 'Step 2b → fed into Step 2c',
    plain:
      'Calories, sugar, fat, etc. are converted to "how unusual is this value?" scores (z-scores) so the model compares fairly across products.',
    result: '7 nutrition signals add objective numbers beyond text',
  },
  {
    name: 'Feature fusion (concatenation)',
    usedInStep: 'Step 2c (right before final MLP)',
    plain:
      'All pieces are stacked into one big vector: LaBSE sentence (768) + max-pool (768) + food hints (30) + structured facts (228) = 1,794 numbers total.',
    result: 'One unified input so the final network sees everything at once',
  },
  {
    name: 'Phrase detection — trigrams (benchmark models)',
    usedInStep: 'XGBoost / TF-IDF baselines (not LaBSE production path)',
    plain:
      'In comparison models, phrases like "palm kernel oil" are read as whole 3-word units, not three separate words — catches compound eco signals.',
    result: 'Fair benchmark baseline; LaBSE handles phrases via embeddings instead',
  },
  {
    name: 'Multilingual LaBSE embeddings',
    usedInStep: 'Step 2a',
    plain:
      'LaBSE was trained on 100+ languages. EU products list ingredients in French, German, English, etc. — same model understands all without separate dictionaries.',
    result: 'Works on multilingual Open Food Facts labels out of the box',
  },
]

const ALGORITHMS_TECHNIQUES: AlgorithmTechnique[] = [
  {
    name: 'MPNet Sentence Encoder',
    plainName: 'Text → meaning numbers (Stage 1 reader)',
    usedInStep: 2,
    stepLabel: 'Step 1 — Food type clustering',
    whatItIs:
      'A pre-trained AI that converts ingredient + packaging text into a list of 768 numbers that capture meaning. "Chocolate spread" and "cocoa hazelnut cream" end up with similar numbers.',
    howItIntegrates:
      'Runs first on your product text. Its output goes into a small classifier (MLP) that guesses which of 30 food clusters the product belongs to.',
    connectsTo: 'Outputs 30 soft probabilities → passed to Step 2c fusion block',
    icon: <Brain className="h-5 w-5" />,
    color: 'from-violet-500 to-purple-600',
  },
  {
    name: 'MLP Classifier (Stage 1)',
    plainName: '30 food-category guesser',
    usedInStep: 2,
    stepLabel: 'Step 1 — Food type clustering',
    whatItIs:
      'A small neural network (Multi-Layer Perceptron) — basically stacked layers that learn patterns from MPNet\'s 768 numbers to pick a food category.',
    howItIntegrates:
      'Sits right after MPNet. Trained on Agribalyse-aligned clusters so environmental context matches real LCA databases.',
    connectsTo: 'Produces soft_probs[30] — not fed to LaBSE, but merged later in Step 2c',
    icon: <Layers className="h-5 w-5" />,
    color: 'from-violet-500 to-purple-600',
  },
  {
    name: 'Salient-First Compaction',
    plainName: 'Reorder ingredients before reading',
    usedInStep: 3,
    stepLabel: 'Step 2a — Smart ingredient reading',
    whatItIs:
      'A preprocessing rule (not a neural net): sort ingredients by eco-impact keywords, deduplicate, cap length. Ensures palm oil / beef appear at the start of what LaBSE reads.',
    howItIntegrates:
      'Runs on raw ingredient text BEFORE LaBSE encoding. Only affects the sentence-reading path and the compact text used for Stage-1-style context.',
    connectsTo: 'Feeds into LaBSE sentence encoder → 768-d vector (path A)',
    icon: <Zap className="h-5 w-5" />,
    color: 'from-cyan-500 to-teal-500',
  },
  {
    name: 'LaBSE Sentence Encoder',
    plainName: 'Multilingual recipe reader',
    usedInStep: 3,
    stepLabel: 'Step 2a — Smart ingredient reading',
    whatItIs:
      'Language-agnostic BERT-style model that reads the compacted ingredient list (+ packaging snippet) as one sentence and outputs 768 meaning numbers.',
    howItIntegrates:
      'Path A of hybrid encoding. Captures overall recipe character: "mostly dairy", "heavy on sugar", etc.',
    connectsTo: '768-d sentence vector → concatenated in Step 2c fusion (1,794 total)',
    icon: <Globe className="h-5 w-5" />,
    color: 'from-cyan-500 to-teal-500',
  },
  {
    name: 'Per-Ingredient Max-Pool LaBSE',
    plainName: 'Worst-ingredient detector',
    usedInStep: 3,
    stepLabel: 'Step 2a — Smart ingredient reading',
    whatItIs:
      'Each ingredient is encoded separately with LaBSE. For each of the 768 dimensions, we keep the maximum value across all ingredients — the "loudest" signal wins.',
    howItIntegrates:
      'Path B of hybrid encoding. Runs in parallel with sentence LaBSE on the original parsed ingredient tokens (not reordered).',
    connectsTo: '768-d max-pool vector → glued next to sentence vector in Step 2c',
    icon: <Target className="h-5 w-5" />,
    color: 'from-cyan-500 to-teal-500',
  },
  {
    name: 'Structured Feature Extraction',
    plainName: 'Packaging + nutrition fact builder',
    usedInStep: 4,
    stepLabel: 'Step 2b — Structured facts',
    whatItIs:
      'Turns packaging tokens, category buckets, certification labels, nutrition values, and ingredient count into a fixed 228-number vector using multi-hot encoding and z-scores.',
    howItIntegrates:
      'Runs on tabular CSV fields (not free text). Independent of LaBSE — catches facts text alone might miss.',
    connectsTo: '228-d structured block → last piece of the 1,794-d fusion vector',
    icon: <Package className="h-5 w-5" />,
    color: 'from-amber-500 to-orange-500',
  },
  {
    name: 'Feature Fusion (Concatenation)',
    plainName: 'Glue all signals into one vector',
    usedInStep: 5,
    stepLabel: 'Step 2c — Final prediction',
    whatItIs:
      'Simple but powerful: stack all feature blocks side by side. No fancy merging — the final neural net learns how to weight each block during training.',
    howItIntegrates:
      'Happens once, right before the final MLP. Ensures every prior step\'s output is visible to the grade predictor simultaneously.',
    connectsTo: '768 + 768 + 30 + 228 = 1,794 inputs → MLP trunk',
    icon: <Layers className="h-5 w-5" />,
    color: 'from-emerald-500 to-green-600',
  },
  {
    name: 'MLP Trunk (512 → 256)',
    plainName: 'Final decision brain',
    usedInStep: 5,
    stepLabel: 'Step 2c — Final prediction',
    whatItIs:
      'Two hidden layers with ReLU activation and dropout. Compresses 1,794 inputs down to 256 learned features that matter most for A–E grading.',
    howItIntegrates:
      'Shared body that both prediction heads attach to — one trunk, two opinions on the grade.',
    connectsTo: 'Feeds both CORAL ordinal head and softmax multiclass head',
    icon: <Cpu className="h-5 w-5" />,
    color: 'from-emerald-500 to-green-600',
  },
  {
    name: 'CORAL Ordinal Head',
    plainName: 'Grade-ladder predictor (ordered)',
    usedInStep: 5,
    stepLabel: 'Step 2c — Final prediction',
    whatItIs:
      'Instead of 5 separate class buttons, learns 4 thresholds: "is it better than B?", "better than C?", etc. Respects that A < B < C < D < E in severity.',
    howItIntegrates:
      'Trained with ordinal loss during model fitting. At prediction time, threshold probabilities convert to 5 class probabilities.',
    connectsTo: '45% weight in final blend with softmax head',
    icon: <Scale className="h-5 w-5" />,
    color: 'from-emerald-500 to-green-600',
  },
  {
    name: 'Softmax Multiclass Head',
    plainName: 'Sharp grade picker',
    usedInStep: 5,
    stepLabel: 'Step 2c — Final prediction',
    whatItIs:
      'Standard 5-class classifier that picks the single best grade with high confidence. Doesn\'t inherently know A is close to B — that\'s why we blend it with CORAL.',
    howItIntegrates:
      'Runs on same 256-d trunk output as CORAL. Provides peaky, confident predictions.',
    connectsTo: '55% weight blended with CORAL → final A–E probabilities → Step 6 dashboard',
    icon: <Sparkles className="h-5 w-5" />,
    color: 'from-green-500 to-emerald-600',
  },
]

type V3ArchitectureViewProps = {
  comparison: V3ComparisonSummary | null
  hybridActive?: boolean
}

function StepBadge({ step }: { step: number }) {
  return (
    <span className="inline-flex items-center rounded-md bg-slate-200/80 dark:bg-slate-700/80 px-2 py-0.5 text-[10px] font-bold text-slate-600 dark:text-slate-300">
      Pipeline step #{step}
    </span>
  )
}

export function V3ArchitectureView({ comparison, hybridActive }: V3ArchitectureViewProps) {
  const [showTechnical, setShowTechnical] = useState(false)
  const labse = comparison?.comparison?.['LaBSE + CORAL v3']

  const featuredTricks = SIMPLE_TRICKS.filter((t) => t.featured)
  const otherTricks = SIMPLE_TRICKS.filter((t) => !t.featured)

  return (
    <div className="space-y-10">
      {/* Hero — plain language */}
      <div className="relative overflow-hidden rounded-3xl border border-cyan-500/25 bg-gradient-to-br from-cyan-600/10 via-violet-600/5 to-emerald-600/10 dark:from-cyan-500/15 p-8 sm:p-10">
        <div className="relative space-y-4 max-w-3xl">
          <Badge variant="info" dot>
            <Lightbulb className="h-3 w-3 mr-1 inline" />
            Easy Guide — No ML jargon required
          </Badge>
          <h2 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-slate-900 dark:text-white">
            How does the AI predict Eco-Score?
          </h2>
          <p className="text-sm text-slate-600 dark:text-slate-300 leading-relaxed">
            Think of it like a <strong>two-step expert review</strong>: first the system figures out{' '}
            <em>what kind of food</em> it is, then it judges <em>how bad the recipe and packaging are</em> for the
            environment. You type ingredients → you get grade A–E.
          </p>
          {labse && (
            <div className="flex flex-wrap gap-2 pt-1">
              <Badge variant="emerald">
                <Target className="h-3 w-3 mr-1 inline" />
                {(labse.accuracy * 100).toFixed(1)}% get exact grade right
              </Badge>
              <Badge variant="info">
                <TrendingUp className="h-3 w-3 mr-1 inline" />
                {(labse.adjacent_accuracy * 100).toFixed(1)}% within one grade (e.g. B vs C)
              </Badge>
            </div>
          )}
        </div>
      </div>

      {/* Visual input → output banner */}
      <div className="flex flex-col sm:flex-row items-stretch gap-3 sm:gap-0 rounded-2xl border border-slate-200 dark:border-slate-800 overflow-hidden">
        <div className="flex-1 bg-slate-100 dark:bg-slate-900/80 p-5 text-center sm:text-left">
          <p className="text-[10px] font-bold uppercase tracking-widest text-slate-500 mb-2">INPUT</p>
          <FileText className="h-8 w-8 text-slate-500 mx-auto sm:mx-0 mb-2" />
          <p className="text-sm font-bold text-slate-900 dark:text-white">Product details</p>
          <p className="text-xs text-slate-500 mt-1">Ingredients · packaging · nutrition</p>
        </div>
        <div className="flex items-center justify-center bg-cyan-500/10 dark:bg-cyan-500/20 px-4 py-2 sm:py-0">
          <ArrowDown className="h-6 w-6 text-cyan-600 sm:rotate-[-90deg]" />
        </div>
        <div className="flex-1 bg-violet-500/10 dark:bg-violet-500/15 p-5 text-center sm:text-left">
          <p className="text-[10px] font-bold uppercase tracking-widest text-violet-600 dark:text-violet-400 mb-2">AI PIPELINE</p>
          <Brain className="h-8 w-8 text-violet-500 mx-auto sm:mx-0 mb-2" />
          <p className="text-sm font-bold text-slate-900 dark:text-white">2 stages, 5 steps</p>
          <p className="text-xs text-slate-500 mt-1">Understand → judge → explain</p>
        </div>
        <div className="flex items-center justify-center bg-cyan-500/10 dark:bg-cyan-500/20 px-4 py-2 sm:py-0">
          <ArrowDown className="h-6 w-6 text-cyan-600 sm:rotate-[-90deg]" />
        </div>
        <div className="flex-1 bg-emerald-500/10 dark:bg-emerald-500/15 p-5 text-center sm:text-left">
          <p className="text-[10px] font-bold uppercase tracking-widest text-emerald-600 dark:text-emerald-400 mb-2">OUTPUT</p>
          <Leaf className="h-8 w-8 text-emerald-500 mx-auto sm:mx-0 mb-2" />
          <p className="text-sm font-bold text-slate-900 dark:text-white">Eco-Score A–E</p>
          <p className="text-xs text-slate-500 mt-1">Grade · confidence · why</p>
        </div>
      </div>

      {/* LaBSE + CORAL production flowchart */}
      <div className="rounded-2xl border border-cyan-500/25 overflow-hidden bg-gradient-to-br from-cyan-500/5 via-slate-50 to-emerald-500/5 dark:from-cyan-500/10 dark:via-slate-900/80 dark:to-emerald-500/10 shadow-sm">
        <div className="px-5 sm:px-6 py-4 border-b border-cyan-500/20 dark:border-cyan-500/15 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-lg font-bold text-slate-900 dark:text-white flex items-center gap-2">
              <Globe className="h-5 w-5 text-cyan-500" />
              LaBSE + CORAL v3 — model flow
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
              Dual LaBSE paths merge with Stage 1 soft probabilities and structured features → MLP → blended CORAL + Softmax → grade A–E.
            </p>
          </div>
          <Badge variant="emerald">Production model</Badge>
        </div>
        <div className="px-4 sm:px-8 py-6 sm:py-8">
          <LabseCoralFlowchart />
        </div>
        <p className="text-[11px] text-center text-slate-500 dark:text-slate-400 px-4 pb-5 italic">
          768 + 768 + 30 + 228 = 1,794 dimensions fed to the final MLP classifier.
        </p>
      </div>

      {/* Pipeline architecture diagram */}
      <div className="rounded-2xl border border-slate-200/80 dark:border-slate-800/80 overflow-hidden bg-gradient-to-br from-slate-50 to-white dark:from-slate-900/80 dark:to-slate-950 shadow-sm">
        <div className="px-5 sm:px-6 py-4 border-b border-slate-200/80 dark:border-slate-800/80 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-lg font-bold text-slate-900 dark:text-white flex items-center gap-2">
              <GitBranch className="h-5 w-5 text-emerald-500" />
              Full two-stage pipeline (overview)
            </h3>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-1">
              Model-agnostic flow — input flows through clustering, text understanding, structured features, fusion, and explainable output.
            </p>
          </div>
          <Badge variant="info">End-to-end</Badge>
        </div>
        <div className="p-3 sm:p-5">
          <img
            src="/pipeline_architecture.png"
            alt="Eco-Score prediction pipeline: Input, Stage 1 food-type clustering, Stage 2a text understanding, Stage 2b structured features, Stage 2c fusion and prediction, Output with grade confidence and explainability"
            className="w-full h-auto rounded-xl border border-slate-200/60 dark:border-slate-700/60"
            loading="lazy"
          />
          <p className="text-[11px] text-center text-slate-500 dark:text-slate-400 mt-3 italic">
            Figure: Two-stage multi-modal Eco-Score pipeline — all signals merge before the final A–E grade prediction.
          </p>
        </div>
      </div>

      {/* Step-by-step journey */}
      <div>
        <h3 className="text-lg font-bold text-slate-900 dark:text-white mb-2 flex items-center gap-2">
          <Sparkles className="h-5 w-5 text-cyan-500" />
          Step-by-step: what happens inside
        </h3>
        <p className="text-xs text-slate-500 dark:text-slate-400 mb-6">
          Follow the path from your product text to the final environmental grade.
        </p>

        <div className="relative space-y-0">
          <div className="absolute left-[27px] top-8 bottom-8 w-0.5 bg-gradient-to-b from-violet-500 via-cyan-500 to-emerald-500 hidden sm:block" />

          {SIMPLE_FLOW.map((s, idx) => (
            <div key={s.step} className="relative flex gap-4 sm:gap-6 pb-8 last:pb-0">
              <div className="relative z-10 shrink-0">
                <div
                  className={`h-14 w-14 rounded-2xl bg-gradient-to-br ${s.color} text-white shadow-lg flex flex-col items-center justify-center`}
                >
                  {s.icon}
                  <span className="text-[9px] font-bold mt-0.5 opacity-90">#{s.step}</span>
                </div>
              </div>

              <Card className="flex-1 overflow-hidden border-slate-200/80 dark:border-slate-800/80">
                <div className={`h-1 bg-gradient-to-r ${s.color}`} />
                <CardContent className="p-4 sm:p-5 space-y-3">
                  <h4 className="text-base font-bold text-slate-900 dark:text-white">{s.title}</h4>

                  <div className="grid gap-2 sm:grid-cols-3 text-xs">
                    <div className="rounded-xl bg-slate-100 dark:bg-slate-800/80 p-3">
                      <p className="text-[10px] font-bold uppercase tracking-wider text-slate-500 mb-1">Goes in</p>
                      <p className="text-slate-700 dark:text-slate-300 leading-relaxed">{s.input}</p>
                    </div>
                    <div className="rounded-xl bg-cyan-500/10 dark:bg-cyan-500/15 border border-cyan-500/20 p-3 sm:col-span-1">
                      <p className="text-[10px] font-bold uppercase tracking-wider text-cyan-700 dark:text-cyan-400 mb-1">
                        What happens
                      </p>
                      <p className="text-slate-700 dark:text-slate-300 leading-relaxed">{s.does}</p>
                    </div>
                    <div className="rounded-xl bg-emerald-500/10 dark:bg-emerald-500/15 border border-emerald-500/20 p-3">
                      <p className="text-[10px] font-bold uppercase tracking-wider text-emerald-700 dark:text-emerald-400 mb-1">
                        Comes out
                      </p>
                      <p className="text-slate-700 dark:text-slate-300 leading-relaxed">{s.output}</p>
                    </div>
                  </div>

                  {s.example && (
                    <p className="text-xs text-slate-500 dark:text-slate-400 italic border-l-2 border-slate-300 dark:border-slate-600 pl-3">
                      Example: {s.example}
                    </p>
                  )}

                  {idx < SIMPLE_FLOW.length - 1 && (
                    <div className="flex justify-center pt-1 sm:hidden">
                      <ArrowDown className="h-5 w-5 text-slate-400" />
                    </div>
                  )}
                </CardContent>
              </Card>
            </div>
          ))}
        </div>
      </div>

      {/* Simple analogy */}
      <div className="rounded-2xl border border-amber-500/30 bg-amber-500/10 p-6">
        <div className="flex items-start gap-3">
          <Lightbulb className="h-6 w-6 text-amber-600 shrink-0 mt-0.5" />
          <div className="space-y-2 text-sm text-slate-700 dark:text-slate-300">
            <p className="font-bold text-slate-900 dark:text-white">Simple analogy</p>
            <p>
              Imagine an environmental auditor with two assistants. <strong>Assistant 1</strong> skims the label and
              says &quot;this looks like a chocolate spread.&quot; <strong>Assistant 2</strong> reads every ingredient
              and packaging detail, highlights problem items (palm oil, plastic), and writes a final report card from A
              to E. Our AI does both jobs automatically — in under a second.
            </p>
          </div>
        </div>
      </div>

      {/* Deep dive — ingredient tricks explained */}
      <div className="space-y-4">
        <div>
          <h3 className="text-lg font-bold text-slate-900 dark:text-white mb-1 flex items-center gap-2">
            <Zap className="h-5 w-5 text-amber-500" />
            Deep dive: the two ingredient tricks (explained simply)
          </h3>
          <p className="text-xs text-slate-500 mb-4">
            These are the hardest parts to understand — here is exactly why we need them and how they work together in{' '}
            <strong>Step 2a</strong>.
          </p>
        </div>

        {/* Visual: two paths diagram */}
        <div className="rounded-2xl border border-cyan-500/25 bg-cyan-500/5 dark:bg-cyan-500/10 p-5 space-y-4">
          <p className="text-xs font-bold text-cyan-800 dark:text-cyan-300 uppercase tracking-wider">
            Step 2a — two parallel reading paths
          </p>
          <div className="grid gap-3 sm:grid-cols-[1fr_auto_1fr_auto_1fr] items-center text-xs">
            <div className="rounded-xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 p-3 text-center">
              <p className="font-bold text-slate-900 dark:text-white mb-1">Raw ingredients</p>
              <p className="text-slate-500">30-item EU list</p>
            </div>
            <ArrowRight className="h-4 w-4 text-slate-400 mx-auto hidden sm:block" />
            <div className="space-y-2">
              <div className="rounded-xl bg-violet-500/15 border border-violet-500/30 p-3">
                <p className="font-bold text-violet-800 dark:text-violet-300">Trick 1: reorder first</p>
                <p className="text-slate-600 dark:text-slate-400 mt-1">palm oil moves to front</p>
              </div>
              <ArrowDown className="h-4 w-4 text-slate-400 mx-auto" />
              <div className="rounded-xl bg-cyan-500/15 border border-cyan-500/30 p-3">
                <p className="font-bold text-cyan-800 dark:text-cyan-300">Path A: read as sentence</p>
                <p className="text-slate-600 dark:text-slate-400 mt-1">→ 768 numbers (overall vibe)</p>
              </div>
            </div>
            <span className="text-slate-400 font-bold text-center">+</span>
            <div className="space-y-2">
              <div className="rounded-xl bg-teal-500/15 border border-teal-500/30 p-3">
                <p className="font-bold text-teal-800 dark:text-teal-300">Trick 2: each ingredient alone</p>
                <p className="text-slate-600 dark:text-slate-400 mt-1">encode palm oil, sugar, flour… separately</p>
              </div>
              <ArrowDown className="h-4 w-4 text-slate-400 mx-auto" />
              <div className="rounded-xl bg-teal-500/15 border border-teal-500/30 p-3">
                <p className="font-bold text-teal-800 dark:text-teal-300">Keep loudest signal (max-pool)</p>
                <p className="text-slate-600 dark:text-slate-400 mt-1">→ 768 numbers (worst offender)</p>
              </div>
            </div>
          </div>
          <p className="text-xs text-slate-600 dark:text-slate-400 text-center">
            Both 768-number blocks are glued together → passed to Step 2c for final A–E grade
          </p>
        </div>

        {featuredTricks.map((t) => (
          <div
            key={t.name}
            className="rounded-2xl border-2 border-amber-500/30 bg-gradient-to-br from-amber-500/5 to-orange-500/5 dark:from-amber-500/10 p-5 sm:p-6 space-y-4"
          >
            <div className="flex flex-wrap items-center gap-2">
              <p className="text-base font-bold text-slate-900 dark:text-white">{t.name}</p>
              <Badge variant="amber">{t.usedInStep}</Badge>
            </div>

            {t.problem && (
              <div className="rounded-xl bg-red-500/10 border border-red-500/20 p-3">
                <p className="text-[10px] font-bold uppercase tracking-wider text-red-600 dark:text-red-400 mb-1">
                  The problem
                </p>
                <p className="text-xs text-slate-700 dark:text-slate-300 leading-relaxed">{t.problem}</p>
              </div>
            )}

            <div className="grid gap-3 sm:grid-cols-2">
              <div className="rounded-xl bg-white/80 dark:bg-slate-900/80 border border-slate-200 dark:border-slate-700 p-3">
                <p className="text-[10px] font-bold uppercase tracking-wider text-cyan-600 dark:text-cyan-400 mb-1">
                  What we do
                </p>
                <p className="text-xs text-slate-700 dark:text-slate-300 leading-relaxed">{t.plain}</p>
                {t.howItWorks && (
                  <p className="text-xs text-slate-500 dark:text-slate-400 mt-2 leading-relaxed">{t.howItWorks}</p>
                )}
              </div>
              {t.analogy && (
                <div className="rounded-xl bg-amber-500/10 border border-amber-500/20 p-3">
                  <p className="text-[10px] font-bold uppercase tracking-wider text-amber-700 dark:text-amber-400 mb-1">
                    Think of it like
                  </p>
                  <p className="text-xs text-slate-700 dark:text-slate-300 leading-relaxed">{t.analogy}</p>
                </div>
              )}
            </div>

            {t.beforeAfter && (
              <div className="grid gap-2 sm:grid-cols-2 text-xs">
                <div className="rounded-lg bg-slate-100 dark:bg-slate-800 p-3">
                  <p className="font-bold text-slate-500 mb-1">❌ Without trick</p>
                  <p className="text-slate-600 dark:text-slate-400 font-mono text-[11px] leading-relaxed">
                    {t.beforeAfter.before}
                  </p>
                </div>
                <div className="rounded-lg bg-emerald-500/10 border border-emerald-500/20 p-3">
                  <p className="font-bold text-emerald-700 dark:text-emerald-400 mb-1">✓ With trick</p>
                  <p className="text-slate-600 dark:text-slate-400 font-mono text-[11px] leading-relaxed">
                    {t.beforeAfter.after}
                  </p>
                </div>
              </div>
            )}

            <p className="text-[11px] font-semibold text-emerald-700 dark:text-emerald-400 rounded-lg bg-emerald-500/10 px-3 py-2">
              Result: {t.result}
            </p>
          </div>
        ))}
      </div>

      {/* Smart tricks — all */}
      <div>
        <h3 className="text-lg font-bold text-slate-900 dark:text-white mb-2">
          All smart tricks that improved accuracy
        </h3>
        <p className="text-xs text-slate-500 mb-5">
          Every improvement we built — each one shows which pipeline step it belongs to.
        </p>
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {otherTricks.map((t) => (
            <div
              key={t.name}
              className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white/60 dark:bg-slate-900/60 p-4 space-y-2"
            >
              <p className="text-sm font-bold text-slate-900 dark:text-white">{t.name}</p>
              <p className="text-[10px] font-semibold text-violet-600 dark:text-violet-400">{t.usedInStep}</p>
              <p className="text-xs text-slate-600 dark:text-slate-400 leading-relaxed">{t.plain}</p>
              <p className="text-[11px] font-semibold text-emerald-700 dark:text-emerald-400 rounded-lg bg-emerald-500/10 px-2 py-1.5">
                → {t.result}
              </p>
            </div>
          ))}
        </div>
      </div>

      {/* Algorithms & Techniques — NEW SECTION */}
      <div className="space-y-5">
        <div>
          <h3 className="text-lg font-bold text-slate-900 dark:text-white mb-1 flex items-center gap-2">
            <Cpu className="h-5 w-5 text-violet-500" />
            Algorithms &amp; techniques — what they are and where they fit
          </h3>
          <p className="text-xs text-slate-500 dark:text-slate-400">
            Each algorithm below maps to a pipeline step. Read top-to-bottom to see how they chain together from input
            to output.
          </p>
        </div>

        {/* Integration flow summary */}
        <div className="rounded-2xl border border-violet-500/25 bg-violet-500/5 dark:bg-violet-500/10 p-5">
          <p className="text-xs font-bold text-violet-800 dark:text-violet-300 mb-3 uppercase tracking-wider">
            How everything connects (one sentence per stage)
          </p>
          <div className="space-y-2 text-xs text-slate-700 dark:text-slate-300">
            <p>
              <strong>Step 1 input</strong> → cleaned text + numbers
            </p>
            <p className="pl-4 border-l-2 border-violet-400">
              <strong>Step 2 (MPNet + MLP):</strong> text → 30 food-category hints
            </p>
            <p className="pl-4 border-l-2 border-cyan-400">
              <strong>Step 3 (LaBSE hybrid):</strong> ingredients → 768 sentence + 768 max-pool vectors
            </p>
            <p className="pl-4 border-l-2 border-amber-400">
              <strong>Step 4 (structured):</strong> packaging/nutrition → 228 fact flags
            </p>
            <p className="pl-4 border-l-2 border-emerald-400">
              <strong>Step 5 (fusion + MLP + CORAL):</strong> glue 1,794 numbers → grade A–E
            </p>
            <p>
              <strong>Step 6 output</strong> → dashboard shows grade + explanation
            </p>
          </div>
        </div>

        {/* Algorithm cards grouped by step */}
        {[2, 3, 4, 5].map((stepNum) => {
          const algos = ALGORITHMS_TECHNIQUES.filter((a) => a.usedInStep === stepNum)
          if (algos.length === 0) return null
          return (
            <div key={stepNum} className="space-y-3">
              <div className="flex items-center gap-2">
                <StepBadge step={stepNum} />
                <span className="text-sm font-semibold text-slate-700 dark:text-slate-300">
                  {algos[0].stepLabel}
                </span>
              </div>
              <div className="grid gap-3 sm:grid-cols-2">
                {algos.map((algo) => (
                  <Card key={algo.name} className="overflow-hidden border-slate-200/80 dark:border-slate-800/80">
                    <div className={`h-1 bg-gradient-to-r ${algo.color}`} />
                    <CardContent className="p-4 space-y-3">
                      <div className="flex items-start gap-3">
                        <div
                          className={`shrink-0 h-9 w-9 rounded-lg bg-gradient-to-br ${algo.color} text-white flex items-center justify-center`}
                        >
                          {algo.icon}
                        </div>
                        <div>
                          <p className="text-sm font-bold text-slate-900 dark:text-white">{algo.plainName}</p>
                          <p className="text-[10px] text-slate-500 font-mono">{algo.name}</p>
                        </div>
                      </div>

                      <div className="space-y-2 text-xs">
                        <div className="rounded-lg bg-slate-100 dark:bg-slate-800/80 p-2.5">
                          <p className="text-[10px] font-bold uppercase tracking-wider text-slate-500 mb-1">
                            What it is
                          </p>
                          <p className="text-slate-700 dark:text-slate-300 leading-relaxed">{algo.whatItIs}</p>
                        </div>
                        <div className="rounded-lg bg-cyan-500/10 dark:bg-cyan-500/15 border border-cyan-500/20 p-2.5">
                          <p className="text-[10px] font-bold uppercase tracking-wider text-cyan-700 dark:text-cyan-400 mb-1">
                            How it works in this step
                          </p>
                          <p className="text-slate-700 dark:text-slate-300 leading-relaxed">{algo.howItIntegrates}</p>
                        </div>
                        <div className="rounded-lg bg-emerald-500/10 dark:bg-emerald-500/15 border border-emerald-500/20 p-2.5">
                          <p className="text-[10px] font-bold uppercase tracking-wider text-emerald-700 dark:text-emerald-400 mb-1">
                            Connects to next step
                          </p>
                          <p className="text-slate-700 dark:text-slate-300 leading-relaxed">{algo.connectsTo}</p>
                        </div>
                      </div>
                    </CardContent>
                  </Card>
                ))}
              </div>
            </div>
          )
        })}
      </div>

      {/* Optional technical section */}
      <div className="rounded-2xl border border-slate-200 dark:border-slate-800 overflow-hidden">
        <button
          type="button"
          onClick={() => setShowTechnical(!showTechnical)}
          className="w-full flex items-center justify-between gap-3 px-5 py-4 bg-slate-50 dark:bg-slate-900/80 hover:bg-slate-100 dark:hover:bg-slate-800/80 transition-colors text-left cursor-pointer"
        >
          <div className="flex items-center gap-2">
            <GitBranch className="h-4 w-4 text-slate-500" />
            <span className="text-sm font-bold text-slate-900 dark:text-white">
              Technical details (for reviewers &amp; developers)
            </span>
          </div>
          {showTechnical ? (
            <ChevronUp className="h-4 w-4 text-slate-500" />
          ) : (
            <ChevronDown className="h-4 w-4 text-slate-500" />
          )}
        </button>

        {showTechnical && (
          <div className="p-5 space-y-4 text-xs text-slate-600 dark:text-slate-300 border-t border-slate-200 dark:border-slate-800">
            <p>
              <strong>Stage 1:</strong> MPNet (all-mpnet-base-v2) + MLP → 30 cluster soft probabilities (94.3% top-1
              on ingredients).
            </p>
            <p>
              <strong>Stage 2 encoder:</strong> LaBSE hybrid — sentence embedding (768-d) + per-ingredient max-pool
              (768-d) on salient-first compacted text.
            </p>
            <p>
              <strong>Structured block:</strong> 228-d — packaging multi-hot (80), category (120), labels (20), 7
              nutrition z-scores, ingredient_count.
            </p>
            <p>
              <strong>Classifier:</strong> MLP trunk (512→256) + CORAL ordinal head (45%) + softmax head (55%) → 5-class
              A–E. Total fused input: 1,794 dimensions.
            </p>
            <p>
              <strong>v3 benchmark:</strong> LaBSE hybrid {labse ? `${(labse.accuracy * 100).toFixed(2)}%` : '62.54%'}{' '}
              exact · {labse ? `${(labse.adjacent_accuracy * 100).toFixed(2)}%` : '91.82%'} adjacent ·{' '}
              {labse ? `${((labse.tier3_accuracy ?? 0) * 100).toFixed(2)}%` : '77.36%'} 3-tier on{' '}
              <code>data/mtl_v3</code>.
            </p>
            {hybridActive && (
              <Badge variant="emerald" className="mt-2">
                Production model: stage2_labse_coral_v3_hybrid.pkl
              </Badge>
            )}
          </div>
        )}
      </div>
    </div>
  )
}
