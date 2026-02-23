"use client";

import { useState } from "react";
import { ExternalLink, BookOpen, Code, Rocket, Settings, Shield, Database, Cpu, Copy, Check, Zap, Network, Boxes } from "lucide-react";

interface DocSection {
  title: string;
  description: string;
  icon: React.ComponentType<{ className?: string }>;
  links: { name: string; href: string }[];
}

const docSections: DocSection[] = [
  {
    title: "Getting Started",
    description: "Install disTensor and train your first model in minutes.",
    icon: Rocket,
    links: [
      { name: "Quick Start", href: "/python-docs/quickstart.html" },
      { name: "Installation", href: "/python-docs/installation.html" },
    ],
  },
  {
    title: "User Guide",
    description: "Learn how to train models, load data, and scale up.",
    icon: BookOpen,
    links: [
      { name: "MNIST Tutorial (E2E)", href: "/python-docs/guide/mnist_tutorial.html" },
      { name: "Training Guide", href: "/python-docs/guide/training.html" },
      { name: "Models", href: "/python-docs/guide/models.html" },
      { name: "Data Loading", href: "/python-docs/guide/data.html" },
      { name: "Distributed Training", href: "/python-docs/guide/distributed.html" },
    ],
  },
  {
    title: "API Reference",
    description: "Comprehensive API documentation for all modules.",
    icon: Code,
    links: [
      { name: "SDK Reference", href: "/python-docs/api/sdk.html" },
      { name: "Neural Networks", href: "/python-docs/api/nn.html" },
      { name: "Core Abstractions", href: "/python-docs/api/core.html" },
      { name: "Execution Engines", href: "/python-docs/api/engine.html" },
    ],
  },
  {
    title: "Storage",
    description: "Checkpoint and model weight storage backends.",
    icon: Database,
    links: [
      { name: "Storage Backends", href: "/python-docs/api/storage.html" },
    ],
  },
  {
    title: "Verification",
    description: "Peer verification and dispute resolution system.",
    icon: Shield,
    links: [
      { name: "Verification System", href: "/python-docs/api/verification.html" },
    ],
  },
  {
    title: "Development",
    description: "Contribute to disTensor development.",
    icon: Settings,
    links: [
      { name: "Contributing", href: "/python-docs/contributing.html" },
      { name: "Changelog", href: "/python-docs/changelog.html" },
    ],
  },
];

interface CodeExample {
  id: string;
  title: string;
  description: string;
  icon: React.ComponentType<{ className?: string }>;
  code: string;
}

const codeExamples: CodeExample[] = [
  {
    id: "local",
    title: "Local Training",
    description: "Train on your own machine",
    icon: Cpu,
    code: `import distensor

# Initialize for local training
distensor.init(mode="local", device="cuda")

# Create a Vision Transformer model
model = distensor.Model.from_config(
    "vit",
    embed_dim=192,
    depth=6,
    num_heads=3,
)

# Load CIFAR-10 dataset
data = distensor.Data("cifar10", batch_size=64)

# Train the model
metrics = distensor.train(model, data, epochs=10)
print(f"Final accuracy: {metrics['accuracy']:.2%}")`,
  },
  {
    id: "distributed",
    title: "Mesh Training",
    description: "Distributed training on remote workers",
    icon: Network,
    code: `import distensor as ds

# Connect to Distensor network
ds.connect(api_key="your-api-key")

# Wait for available workers
client = ds.get_client()
client.wait_for_workers(min_workers=2, timeout=30)

# Define model and data
model = ds.Model.from_config(
    "minigpt",
    vocab_size=256,
    embed_dim=128,
    num_layers=4,
)
data = ds.Data(
    source=ds.DataSource.from_synthetic_text(
        num_samples=1000,
        seq_len=64,
        vocab_size=256,
    ),
    batch_size=16,
)
optimizer = ds.OptimizerSpec(name="adamw", lr=3e-3)

# Train on the mesh
with ds.mesh(min_workers=2) as mesh:
    job = mesh.train(
        model=model,
        data=data,
        epochs=50,
        optimizer=optimizer,
        loss="cross_entropy",
    )
    print(f"Job submitted: {job.id}")

    # Wait for completion with progress
    metrics = mesh.wait(job.id, timeout=600)
    print(f"Training complete! Loss: {metrics['final_loss']:.4f}")`,
  },
  {
    id: "custom",
    title: "Custom Models",
    description: "Train your own PyTorch models",
    icon: Boxes,
    code: `import torch.nn as nn
import distensor as ds

# Define your custom PyTorch model
class TinyGPT(nn.Module):
    def __init__(self, vocab_size=256, embed_dim=64, num_layers=2):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, embed_dim)
        self.layers = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                embed_dim, nhead=2, batch_first=True
            ),
            num_layers=num_layers,
        )
        self.lm_head = nn.Linear(embed_dim, vocab_size)

    def forward(self, x):
        x = self.tok_emb(x)
        x = self.layers(x)
        return self.lm_head(x)

# Connect and train your model remotely
ds.connect(api_key="your-api-key")

model = ds.Model(
    ds.ModelSpec.from_factory(
        TinyGPT,
        vocab_size=256,
        embed_dim=64,
        num_layers=2,
    )
)

with ds.mesh(min_workers=1) as mesh:
    job = mesh.train(
        model=model,
        data=data,
        epochs=10,
        optimizer=ds.OptimizerSpec(name="adamw", lr=1e-3),
    )
    mesh.wait(job.id)`,
  },
  {
    id: "callbacks",
    title: "Progress Tracking",
    description: "Monitor training with callbacks",
    icon: Zap,
    code: `import distensor as ds

ds.connect(api_key="your-api-key")

# Define progress callback
def on_progress(event):
    epoch = event.epoch + 1
    loss = event.metrics.get("loss", 0)
    acc = event.metrics.get("accuracy", 0)
    print(f"Epoch {epoch:02d} | Loss: {loss:.4f} | Acc: {acc:.2%}")

# Setup model and data
model = ds.Model.from_config("vit", embed_dim=192)
data = ds.Data("cifar10", batch_size=64)

# Train with progress monitoring
with ds.mesh(min_workers=1) as mesh:
    job = mesh.train(
        model=model,
        data=data,
        epochs=20,
        on_progress=on_progress,  # Called after each epoch
    )

    # Wait with final progress reporting
    final = mesh.wait(job.id, on_progress=on_progress)
    print(f"\\nTraining complete!")
    print(f"Final loss: {final['loss']:.4f}")
    print(f"Final accuracy: {final['accuracy']:.2%}")`,
  },
];

function CodeExamples() {
  const [activeTab, setActiveTab] = useState("local");
  const [copied, setCopied] = useState(false);

  const activeExample = codeExamples.find((ex) => ex.id === activeTab)!;

  const copyCode = () => {
    navigator.clipboard.writeText(activeExample.code);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  // Tokenize and highlight Python code
  const highlightCode = (code: string) => {
    const lines = code.split("\n");
    
    return lines.map((line, lineIndex) => {
      // Comments
      if (line.trim().startsWith("#")) {
        return (
          <div key={lineIndex} className="text-slate-500 italic">
            {line}
          </div>
        );
      }

      // Tokenize the line
      const tokens: { type: string; value: string }[] = [];
      let remaining = line;
      
      while (remaining.length > 0) {
        // Try to match patterns in order of priority
        let matched = false;

        // Strings (f-strings and regular)
        const stringMatch = remaining.match(/^(f?)"([^"]*)"/);
        if (stringMatch) {
          tokens.push({ type: "string", value: stringMatch[0] });
          remaining = remaining.slice(stringMatch[0].length);
          matched = true;
          continue;
        }

        // Keywords
        const keywordMatch = remaining.match(/^(import|from|as|def|class|return|with|if|else|for|in|print|super|self)\b/);
        if (keywordMatch) {
          tokens.push({ type: keywordMatch[1] === "self" ? "self" : "keyword", value: keywordMatch[0] });
          remaining = remaining.slice(keywordMatch[0].length);
          matched = true;
          continue;
        }

        // Numbers
        const numberMatch = remaining.match(/^\d+(?:\.\d+)?(?:e[+-]?\d+)?/);
        if (numberMatch) {
          tokens.push({ type: "number", value: numberMatch[0] });
          remaining = remaining.slice(numberMatch[0].length);
          matched = true;
          continue;
        }

        // Method/function calls (after dot)
        const methodMatch = remaining.match(/^\.([a-zA-Z_][a-zA-Z0-9_]*)\(/);
        if (methodMatch) {
          tokens.push({ type: "plain", value: "." });
          tokens.push({ type: "method", value: methodMatch[1] });
          tokens.push({ type: "plain", value: "(" });
          remaining = remaining.slice(methodMatch[0].length);
          matched = true;
          continue;
        }

        // Named parameters (identifier followed by =)
        const paramMatch = remaining.match(/^([a-zA-Z_][a-zA-Z0-9_]*)=/);
        if (paramMatch) {
          tokens.push({ type: "param", value: paramMatch[1] });
          tokens.push({ type: "plain", value: "=" });
          remaining = remaining.slice(paramMatch[0].length);
          matched = true;
          continue;
        }

        // Identifiers
        const identMatch = remaining.match(/^[a-zA-Z_][a-zA-Z0-9_]*/);
        if (identMatch) {
          tokens.push({ type: "ident", value: identMatch[0] });
          remaining = remaining.slice(identMatch[0].length);
          matched = true;
          continue;
        }

        // Whitespace and other characters
        if (!matched) {
          tokens.push({ type: "plain", value: remaining[0] });
          remaining = remaining.slice(1);
        }
      }

      // Render tokens
      return (
        <div key={lineIndex} className="text-slate-300">
          {tokens.map((token, i) => {
            switch (token.type) {
              case "keyword":
                return <span key={i} className="text-fuchsia-400">{token.value}</span>;
              case "self":
                return <span key={i} className="text-orange-300">{token.value}</span>;
              case "string":
                return <span key={i} className="text-amber-300">{token.value}</span>;
              case "number":
                return <span key={i} className="text-cyan-400">{token.value}</span>;
              case "method":
                return <span key={i} className="text-yellow-300">{token.value}</span>;
              case "param":
                return <span key={i} className="text-orange-300">{token.value}</span>;
              case "ident":
                return <span key={i} className="text-blue-300">{token.value}</span>;
              default:
                return <span key={i}>{token.value}</span>;
            }
          })}
        </div>
      );
    });
  };

  return (
    <div className="rounded-xl border border-border overflow-hidden bg-gradient-to-br from-slate-950 via-slate-900 to-slate-950">
      {/* Tab Header */}
      <div className="flex items-center border-b border-slate-800 bg-slate-900/80 backdrop-blur">
        <div className="flex overflow-x-auto scrollbar-hide">
          {codeExamples.map((example) => {
            const Icon = example.icon;
            const isActive = activeTab === example.id;
            return (
              <button
                key={example.id}
                onClick={() => setActiveTab(example.id)}
                className={`flex items-center gap-2 px-4 py-3 text-sm font-medium transition-all whitespace-nowrap border-b-2 ${
                  isActive
                    ? "border-emerald-400 text-emerald-400 bg-emerald-400/5"
                    : "border-transparent text-slate-400 hover:text-slate-200 hover:bg-slate-800/50"
                }`}
              >
                <Icon className="h-4 w-4" />
                <span className="hidden sm:inline">{example.title}</span>
              </button>
            );
          })}
        </div>
        <div className="ml-auto px-4">
          <button
            onClick={copyCode}
            className="flex items-center gap-1.5 rounded-md px-2.5 py-1.5 text-xs font-medium text-slate-400 transition-all hover:text-white hover:bg-slate-800"
          >
            {copied ? (
              <>
                <Check className="h-3.5 w-3.5 text-emerald-400" />
                <span className="text-emerald-400">Copied!</span>
              </>
            ) : (
              <>
                <Copy className="h-3.5 w-3.5" />
                <span>Copy</span>
              </>
            )}
          </button>
        </div>
      </div>

      {/* Tab Description */}
      <div className="px-5 py-3 border-b border-slate-800/50 bg-slate-900/30">
        <p className="text-sm text-slate-400">
          <span className="text-slate-200 font-medium">{activeExample.title}</span>
          {" — "}
          {activeExample.description}
        </p>
      </div>

      {/* Code Block */}
      <div className="p-5 overflow-x-auto">
        <pre className="font-mono text-[13px] leading-relaxed">
          <code>{highlightCode(activeExample.code)}</code>
        </pre>
      </div>

      {/* Footer Hint */}
      <div className="px-5 py-3 border-t border-slate-800/50 bg-slate-900/30 flex items-center justify-between">
        <span className="text-xs text-slate-500">
          Python 3.9+ required • GPU recommended for training
        </span>
        <a
          href="/python-docs/quickstart.html"
          target="_blank"
          rel="noopener noreferrer"
          className="flex items-center gap-1 text-xs text-emerald-400 hover:text-emerald-300 transition-colors"
        >
          View full quickstart guide
          <ExternalLink className="h-3 w-3" />
        </a>
      </div>
    </div>
  );
}

export default function DocsPage() {
  const [searchQuery, setSearchQuery] = useState("");

  const filteredSections = docSections.filter((section) => {
    const query = searchQuery.toLowerCase();
    return (
      section.title.toLowerCase().includes(query) ||
      section.description.toLowerCase().includes(query) ||
      section.links.some((link) => link.name.toLowerCase().includes(query))
    );
  });

  return (
    <div className="space-y-8">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-3xl font-bold tracking-tight">Documentation</h2>
          <p className="text-muted-foreground">
            Python SDK reference and guides for disTensor.
          </p>
        </div>
        <a
          href="/python-docs/index.html"
          target="_blank"
          rel="noopener noreferrer"
          className="flex items-center gap-2 rounded-lg bg-primary px-4 py-2 text-sm font-medium text-primary-foreground transition-colors hover:bg-primary/90"
        >
          <BookOpen className="h-4 w-4" />
          Open Full Docs
          <ExternalLink className="h-3 w-3" />
        </a>
      </div>

      {/* Search */}
      <div className="relative">
        <input
          type="text"
          placeholder="Search documentation..."
          value={searchQuery}
          onChange={(e) => setSearchQuery(e.target.value)}
          className="w-full rounded-lg border border-border bg-card px-4 py-3 text-foreground placeholder:text-muted-foreground focus:border-primary focus:outline-none focus:ring-1 focus:ring-primary"
        />
      </div>

      {/* Code Examples with Tabs */}
      <CodeExamples />

      {/* Documentation Sections */}
      <div className="grid gap-6 md:grid-cols-2 lg:grid-cols-3">
        {filteredSections.map((section) => (
          <div
            key={section.title}
            className="group rounded-xl border border-border bg-card p-6 transition-all hover:border-primary/50 hover:shadow-lg hover:shadow-primary/5"
          >
            <div className="flex items-center gap-3 mb-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-primary/10 text-primary">
                <section.icon className="h-5 w-5" />
              </div>
              <h3 className="font-semibold">{section.title}</h3>
            </div>
            <p className="text-sm text-muted-foreground mb-4">
              {section.description}
            </p>
            <div className="space-y-2">
              {section.links.map((link) => (
                <a
                  key={link.name}
                  href={link.href}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="flex items-center justify-between rounded-md px-3 py-2 text-sm transition-colors hover:bg-accent"
                >
                  <span>{link.name}</span>
                  <ExternalLink className="h-3 w-3 text-muted-foreground opacity-0 transition-opacity group-hover:opacity-100" />
                </a>
              ))}
            </div>
          </div>
        ))}
      </div>

      {/* Install Command */}
      <div className="rounded-xl border border-border bg-card p-6">
        <h3 className="font-semibold mb-4">Installation</h3>
        <div className="flex items-center gap-4">
          <code className="flex-1 rounded-lg bg-secondary px-4 py-3 font-mono text-sm">
            pip install distensor
          </code>
          <button
            onClick={() => navigator.clipboard.writeText("pip install distensor")}
            className="rounded-lg border border-border px-4 py-2 text-sm font-medium transition-colors hover:bg-accent"
          >
            Copy
          </button>
        </div>
      </div>

      {/* Links */}
      <div className="flex flex-wrap gap-4 pt-4 border-t border-border">
        <a
          href="https://github.com/distensor/distensor"
          target="_blank"
          rel="noopener noreferrer"
          className="flex items-center gap-2 text-sm text-muted-foreground hover:text-foreground"
        >
          GitHub Repository
          <ExternalLink className="h-3 w-3" />
        </a>
        <a
          href="https://pypi.org/project/distensor/"
          target="_blank"
          rel="noopener noreferrer"
          className="flex items-center gap-2 text-sm text-muted-foreground hover:text-foreground"
        >
          PyPI Package
          <ExternalLink className="h-3 w-3" />
        </a>
        <a
          href="/python-docs/contributing.html"
          target="_blank"
          rel="noopener noreferrer"
          className="flex items-center gap-2 text-sm text-muted-foreground hover:text-foreground"
        >
          Contributing Guide
          <ExternalLink className="h-3 w-3" />
        </a>
      </div>
    </div>
  );
}

