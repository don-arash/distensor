import { Badge, Button, Card } from '@distensor/ui-kit';

const features = [
  {
    title: 'Explicit 4D parallelism',
    description:
      'Dial in data, tensor, pipeline, and sequence parallelism with deterministic execution plans.',
  },
  {
    title: 'Driver-mediated control',
    description:
      'Keep your training loop in the user process while workers execute shards and sync directly.',
  },
  {
    title: 'Mesh-aware planning',
    description:
      'Query heterogeneous resources, estimate cost, and validate topology before you commit.',
  },
  {
    title: 'Production-first primitives',
    description:
      'AllReduce, P2P transfers, checkpoint streaming, and topology registries are built in.',
  },
];

const useCases = [
  {
    title: 'Scale large transformer training',
    description:
      'Split massive models across consumer GPUs with explicit sharding and pipeline schedules.',
  },
  {
    title: 'Burst capacity for research',
    description:
      'Reserve mesh capacity for short-lived experiments without rewriting your training loop.',
  },
  {
    title: 'Hybrid on-prem + cloud',
    description:
      'Mix local nodes and remote providers while keeping a single control plane.',
  },
];

const stats = [
  { label: 'Parallelism dimensions', value: '4' },
  { label: 'Execution modes', value: '5' },
  { label: 'Control plane services', value: '6+' },
  { label: 'Sync primitives', value: '10+' },
];

const docs = [
  {
    title: 'Quickstart',
    description: 'Install disTensor, define your parallel config, and run your first job.',
  },
  {
    title: 'Architecture',
    description: 'Understand the driver-mediated execution model and the control plane layout.',
  },
  {
    title: 'API reference',
    description: 'Explore the Python APIs, service clients, and configuration specs.',
  },
];

const faqs = [
  {
    question: 'How is disTensor different from standard data parallel training?',
    answer:
      'disTensor exposes all four dimensions of parallelism and builds an immutable execution plan so you can reason about performance and topology upfront.',
  },
  {
    question: 'Do I need to change my PyTorch model?',
    answer:
      'No. Wrap your module with DistributedModel, provide StageMapping and TensorParallelSpec, and keep the rest of your training loop intact.',
  },
  {
    question: 'Is there a hosted service?',
    answer:
      'The cloud control plane is in active development. The stack is production-ready for self-managed deployments today.',
  },
];

export default function App() {
  const handleDocsClick = () => {
    window.location.assign('/docs/');
  };

  return (
    <div className="min-h-screen bg-[rgb(var(--dt-bg))]">
      <header className="sticky top-0 z-50 border-b border-[rgb(var(--dt-border))] bg-[rgb(var(--dt-surface))/0.9] backdrop-blur">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-6 py-4">
          <div className="flex items-center gap-2">
            <span className="text-lg font-semibold text-slate-900">disTensor</span>
            <Badge variant="info" size="sm">
              Cloud-ready
            </Badge>
          </div>
          <nav className="hidden items-center gap-6 text-sm font-medium text-slate-600 md:flex">
            <a href="#motivation" className="hover:text-slate-900">
              Motivation
            </a>
            <a href="#features" className="hover:text-slate-900">
              Features
            </a>
            <a href="#docs" className="hover:text-slate-900">
              Docs
            </a>
            <a href="#how-it-works" className="hover:text-slate-900">
              How it works
            </a>
            <a href="#faq" className="hover:text-slate-900">
              FAQ
            </a>
          </nav>
          <Button variant="primary" size="sm" onClick={handleDocsClick} aria-label="Read the docs">
            Read docs
          </Button>
        </div>
      </header>

      <main>
        <section
          id="hero"
          className="relative overflow-hidden bg-gradient-to-b from-primary-50 via-white to-white"
        >
          <div className="mx-auto flex max-w-6xl flex-col gap-10 px-6 py-20 md:flex-row md:items-center">
            <div className="flex-1">
              <Badge variant="info" className="mb-4">
                Decentralized distributed training
              </Badge>
              <h1 className="text-4xl font-semibold tracking-tight text-slate-900 sm:text-5xl">
                Train large models on heterogeneous compute without hiding the complexity.
              </h1>
              <p className="mt-5 text-lg text-slate-600">
                disTensor gives you explicit control over 4D parallelism, deterministic execution
                plans, and a control plane built for scale. Keep PyTorch semantics and ship reliable
                distributed training on real hardware.
              </p>
              <div className="mt-8 flex flex-wrap gap-4">
                <Button
                  variant="primary"
                  size="lg"
                  onClick={handleDocsClick}
                  aria-label="Get started with disTensor docs"
                >
                  Get started
                </Button>
                <Button
                  variant="secondary"
                  size="lg"
                  onClick={() => {
                    window.location.hash = 'how-it-works';
                  }}
                  aria-label="See how it works"
                >
                  See how it works
                </Button>
              </div>
            </div>
            <div className="flex-1">
              <Card className="border-primary-100 bg-white/70 shadow-lg">
                <div className="space-y-6">
                  <div>
                    <p className="text-sm font-semibold text-primary-600">Execution plan</p>
                    <p className="mt-2 text-xl font-semibold text-slate-900">
                      Immutable, validated, repeatable
                    </p>
                    <p className="mt-2 text-sm text-slate-600">
                      Compile once, run forever. disTensor validates topology, scheduling, and
                      synchronization before training begins.
                    </p>
                  </div>
                  <div className="grid gap-3 text-sm text-slate-600">
                    <div className="flex items-center justify-between rounded-lg bg-slate-50 px-4 py-3">
                      <span>Pipeline schedule</span>
                      <span className="font-medium text-slate-900">1F1B</span>
                    </div>
                    <div className="flex items-center justify-between rounded-lg bg-slate-50 px-4 py-3">
                      <span>Tensor sync</span>
                      <span className="font-medium text-slate-900">Ring AllReduce</span>
                    </div>
                    <div className="flex items-center justify-between rounded-lg bg-slate-50 px-4 py-3">
                      <span>DP replicas</span>
                      <span className="font-medium text-slate-900">4</span>
                    </div>
                  </div>
                </div>
              </Card>
            </div>
          </div>
        </section>

        <section id="motivation" className="mx-auto max-w-6xl px-6 py-16">
          <div className="grid gap-10 md:grid-cols-[1.2fr_1fr] md:items-center">
            <div>
              <h2 className="text-3xl font-semibold text-slate-900">
                Distributed training without opaque automation.
              </h2>
              <p className="mt-4 text-lg text-slate-600">
                Traditional platforms hide sharding decisions and make performance tuning a black
                box. disTensor surfaces the decisions you need to control latency, cost, and
                throughput on heterogeneous hardware.
              </p>
            </div>
            <Card className="border-slate-200 bg-slate-50">
              <div className="space-y-4">
                <div>
                  <p className="text-sm font-semibold text-slate-900">Why now?</p>
                  <p className="mt-2 text-sm text-slate-600">
                    Consumer GPUs, elastic providers, and model scale demand a platform that is
                    explicit, deterministic, and deeply observable.
                  </p>
                </div>
                <div className="flex flex-wrap gap-2">
                  <Badge variant="success">Deterministic plans</Badge>
                  <Badge variant="info">Mesh-aware</Badge>
                  <Badge variant="warning">Heterogeneous nodes</Badge>
                </div>
              </div>
            </Card>
          </div>
        </section>

        <section id="about" className="bg-[rgb(var(--dt-muted))]">
          <div className="mx-auto max-w-6xl px-6 py-16">
            <div className="grid gap-8 md:grid-cols-2">
              <div>
                <h2 className="text-3xl font-semibold text-slate-900">Built for experts.</h2>
                <p className="mt-4 text-lg text-slate-600">
                  disTensor is designed for teams who already understand distributed training and
                  want full control over topology, synchronization, and performance trade-offs.
                </p>
              </div>
              <div className="space-y-4 text-sm text-slate-600">
                <p>
                  The platform keeps the user in charge: the driver process orchestrates training,
                  while the hub coordinates topology and the workers execute shards and sync
                  directly.
                </p>
                <p>
                  You get explicit sharding specs, structured topology management, and a clear
                  control plane for orchestration.
                </p>
              </div>
            </div>
          </div>
        </section>

        <section id="features" className="mx-auto max-w-6xl px-6 py-16">
          <div className="flex items-center justify-between">
            <h2 className="text-3xl font-semibold text-slate-900">Features</h2>
            <Badge variant="info">Production-ready</Badge>
          </div>
          <div className="mt-8 grid gap-6 md:grid-cols-2">
            {features.map((feature) => (
              <Card key={feature.title} className="border-slate-200">
                <h3 className="text-lg font-semibold text-slate-900">{feature.title}</h3>
                <p className="mt-2 text-sm text-slate-600">{feature.description}</p>
              </Card>
            ))}
          </div>
        </section>

        <section id="docs" className="bg-[rgb(var(--dt-surface))]">
          <div className="mx-auto max-w-6xl px-6 py-16">
            <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
              <div>
                <h2 className="text-3xl font-semibold text-slate-900">Docs</h2>
                <p className="mt-2 text-lg text-slate-600">
                  Everything you need to deploy disTensor in production.
                </p>
              </div>
              <Button variant="secondary" size="lg" onClick={handleDocsClick}>
                Open documentation
              </Button>
            </div>
            <div className="mt-8 grid gap-6 md:grid-cols-3">
              {docs.map((doc) => (
                <Card key={doc.title} className="border-slate-200">
                  <h3 className="text-lg font-semibold text-slate-900">{doc.title}</h3>
                  <p className="mt-2 text-sm text-slate-600">{doc.description}</p>
                  <Button
                    className="mt-4"
                    variant="ghost"
                    size="sm"
                    onClick={handleDocsClick}
                  >
                    Read more
                  </Button>
                </Card>
              ))}
            </div>
          </div>
        </section>

        <section id="use-cases" className="bg-[rgb(var(--dt-surface))]">
          <div className="mx-auto max-w-6xl px-6 py-16">
            <h2 className="text-3xl font-semibold text-slate-900">Use cases</h2>
            <div className="mt-8 grid gap-6 md:grid-cols-3">
              {useCases.map((useCase) => (
                <Card key={useCase.title} className="border-slate-200">
                  <h3 className="text-lg font-semibold text-slate-900">{useCase.title}</h3>
                  <p className="mt-2 text-sm text-slate-600">{useCase.description}</p>
                </Card>
              ))}
            </div>
          </div>
        </section>

        <section id="how-it-works" className="bg-[rgb(var(--dt-muted))]">
          <div className="mx-auto max-w-6xl px-6 py-16">
            <div className="grid gap-10 md:grid-cols-[1.1fr_1fr] md:items-center">
              <div>
                <h2 className="text-3xl font-semibold text-slate-900">How it works</h2>
                <p className="mt-4 text-lg text-slate-600">
                  disTensor builds a driver-mediated execution plan and uses the hub to coordinate
                  topology, leaving data plane transfers between workers for low-latency sync.
                </p>
              </div>
              <div className="space-y-4">
                {[
                  'Define your stage mapping and tensor parallel specs.',
                  'Compile an execution plan with topology validation.',
                  'Deploy workers that execute shards and sync directly.',
                  'Run training steps with explicit pipeline schedules.',
                ].map((step, index) => (
                  <div
                    key={step}
                    className="flex items-start gap-4 rounded-lg border border-slate-200 bg-[rgb(var(--dt-surface))] px-4 py-3"
                  >
                    <span className="flex h-8 w-8 items-center justify-center rounded-full bg-primary-100 text-sm font-semibold text-primary-700">
                      {index + 1}
                    </span>
                    <p className="text-sm text-slate-600">{step}</p>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </section>

        <section id="stats" className="mx-auto max-w-6xl px-6 py-16">
          <h2 className="text-3xl font-semibold text-slate-900">At a glance</h2>
          <div className="mt-8 grid gap-6 sm:grid-cols-2 lg:grid-cols-4">
            {stats.map((stat) => (
              <Card key={stat.label} className="border-slate-200 text-center">
                <p className="text-3xl font-semibold text-slate-900">{stat.value}</p>
                <p className="mt-2 text-sm text-slate-600">{stat.label}</p>
              </Card>
            ))}
          </div>
        </section>

        <section id="cta" className="bg-primary-600">
          <div className="mx-auto max-w-6xl px-6 py-16 text-white">
            <div className="flex flex-col items-start justify-between gap-6 md:flex-row md:items-center">
              <div>
                <h2 className="text-3xl font-semibold">Start building with disTensor today.</h2>
                <p className="mt-3 text-base text-primary-100">
                  Explore the architecture, run the sandbox, and plan your next-scale training
                  run.
                </p>
              </div>
              <Button
                variant="secondary"
                size="lg"
                onClick={handleDocsClick}
                aria-label="Go to disTensor docs"
              >
                Read the docs
              </Button>
            </div>
          </div>
        </section>

        <section id="faq" className="mx-auto max-w-6xl px-6 py-16">
          <h2 className="text-3xl font-semibold text-slate-900">FAQ</h2>
          <div className="mt-8 grid gap-6 md:grid-cols-3">
            {faqs.map((item) => (
              <Card key={item.question} className="border-slate-200">
                <h3 className="text-base font-semibold text-slate-900">{item.question}</h3>
                <p className="mt-3 text-sm text-slate-600">{item.answer}</p>
              </Card>
            ))}
          </div>
        </section>
      </main>

      <footer className="border-t border-[rgb(var(--dt-border))] bg-[rgb(var(--dt-surface))]">
        <div className="mx-auto flex max-w-6xl flex-col items-start justify-between gap-6 px-6 py-10 md:flex-row">
          <div>
            <p className="text-sm font-semibold text-slate-900">disTensor</p>
            <p className="mt-2 text-sm text-slate-600">
              Decentralized distributed training with explicit control.
            </p>
          </div>
          <div className="flex flex-wrap gap-4 text-sm text-slate-600">
            <a href="#features" className="hover:text-slate-900">
              Features
            </a>
            <a href="#docs" className="hover:text-slate-900">
              Docs
            </a>
            <a href="#use-cases" className="hover:text-slate-900">
              Use cases
            </a>
            <a href="/docs/" className="hover:text-slate-900">
              Docs
            </a>
          </div>
        </div>
      </footer>
    </div>
  );
}
