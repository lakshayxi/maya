# Claude Code: Plan-Then-Build Workflow System

A complete setup guide for using Claude Code with a disciplined, production-grade
development workflow. Designed to prevent the common failure: jumping into code,
making hidden assumptions, and debugging by guessing.

---

## Table of Contents

1. Prerequisites & Installation
2. Project Setup (5 minutes)
3. How the Workflow Works
4. Command Reference
5. Daily Usage Patterns
6. Tips from Production Usage
7. Customizing for Your Project

---

## 1. Prerequisites & Installation

### Install Claude Code

You need Node.js 18+ installed first.

```bash
# Check Node.js version
node -v  # must be 18+

# Install Claude Code globally
npm install -g @anthropic-ai/claude-code

# Verify installation
claude --version
```

You'll need a Claude subscription (Pro, Max, Teams, or Enterprise) or API access.
On first launch, Claude Code will walk you through authentication via OAuth.

### First Launch

```bash
# Navigate to your project directory (or create one)
mkdir my-project && cd my-project

# Launch Claude Code
claude

# Or, skip the permission prompts for faster iteration (your call on risk tolerance)
# claude --dangerously-skip-permissions
```

---

## 2. Project Setup (5 minutes)

### Option A: Copy the template files (recommended)

Copy the entire contents of this package into your project root:

```bash
# From the directory containing these files:
cp CLAUDE.md /path/to/your-project/
cp -r .claude/ /path/to/your-project/
mkdir -p /path/to/your-project/docs
cp docs/PLAN.md docs/PROGRESS.md docs/DECISIONS.md /path/to/your-project/docs/
```

Then edit `CLAUDE.md` to fill in your project-specific details:
- Replace `[PROJECT_NAME]` with your project name
- Replace `[ENV_NAME]` with your conda environment name
- Update the language/framework section
- Update build & test commands
- Update the project structure to match yours

### Option B: Let Claude Code generate it

```bash
cd your-project
claude
# Then type:
/init
```

This generates a starter CLAUDE.md. Then manually add the workflow rules
from the template, or copy the `.claude/commands/` directory for the slash commands.

### Verify Setup

Inside a Claude Code session:

```
/help
```

You should see your custom commands listed: `/plan`, `/review`, `/debug`,
`/document`, `/sanity-check`, `/implement`, `/progress`.

---

## 3. How the Workflow Works

### The Core Loop

```
/plan [feature]          → Design before coding
  ↓ (get approval)
/sanity-check [milestone] → Validate assumptions, write test stubs
  ↓ (no red flags)
/implement [milestone]    → Write code incrementally
  ↓ (tests pass)
/review [what changed]    → Critical self-review
  ↓ (no critical issues)
/document [what was built] → Update docs
  ↓
git commit               → One logical change per commit
```

### Phase Gates

Each phase has a gate — you don't move forward until it passes:

| Phase | Gate | Who decides |
|-------|------|-------------|
| Plan | Human says "approved" | You |
| Sanity Check | No red flags, test stubs exist | Claude + You |
| Implement | All tests pass | Automated |
| Review | No critical issues | Claude + You |
| Document | Docs updated | Claude |

### Plan Mode (your best friend)

Press `Shift+Tab` twice to enter plan mode. In this mode, Claude reads and
analyzes but CANNOT edit files. Use it for:

- Understanding a codebase before changing it
- Designing architecture
- Investigating bugs before fixing them

To implement after planning:
1. Review the plan Claude produces
2. Press `Shift+Tab` to return to normal mode
3. Say "implement the plan" or use `/implement`

### When Things Break

Use `/debug [description of issue]`. This forces Claude to:
1. Reproduce the issue
2. List hypotheses ranked by likelihood
3. Test one at a time
4. Fix the root cause, not the symptom

**The critical rule**: if the same fix has been tried twice and failed, Claude
must stop and reassess fundamentally rather than keep patching.

---

## 4. Command Reference

### /plan [feature description]
**When**: Starting any new feature, module, or milestone.
**What it does**: Forces Claude through problem understanding → research →
architecture → milestones → risk assessment. Writes output to `docs/PLAN.md`.
**Does NOT**: Write any implementation code.

### /sanity-check [milestone]
**When**: Before implementing a specific milestone.
**What it does**: Verifies dependencies, defines expected behavior, writes test
stubs, checks for red flags.
**Output**: Test stubs in test files, GO/NO-GO recommendation.

### /implement [milestone]
**When**: After plan is approved and sanity check passes.
**What it does**: Writes code incrementally, runs tests, updates progress docs.
**Rules**: Reports failures instead of silently fixing. Stops after 2 failed attempts.

### /review [what changed]
**When**: After implementation, before committing.
**What it does**: Critical review for correctness, assumptions, edge cases,
data integrity, performance, maintainability.
**Output**: Issue list with severity/location/problem/fix.

### /debug [issue description]
**When**: Something is broken.
**What it does**: Enforces the evidence-based debugging protocol.
**Rules**: No guessing. Hypothesize → test → fix root cause.

### /document [what to document]
**When**: After a milestone is complete.
**What it does**: Updates PROGRESS.md, DECISIONS.md, docstrings, README as needed.

### /progress [optional: specific area]
**When**: Anytime you want a status check.
**What it does**: Reads plan + progress + decisions docs, reports status, flags risks.

### Built-in commands you should know

| Command | What it does |
|---------|-------------|
| `/clear` | Wipes conversation context. Use between unrelated tasks. |
| `/compact` | Summarizes old context to free space. Use at ~70% context. |
| `/cost` | Shows current session token usage and cost. |
| `/model` | Switch between Opus and Sonnet mid-session. |
| `/init` | Generate/update CLAUDE.md from project scan. |
| `Shift+Tab` | Cycle: normal → auto-accept → plan mode. |
| `Esc+Esc` | Rewind menu — undo code changes AND conversation. |
| `#` | Add a note to CLAUDE.md without leaving the session. |

---

## 5. Daily Usage Patterns

### Starting a new feature

```
# 1. Clear any old context
/clear

# 2. Enter plan mode (Shift+Tab twice)
# 3. Ask Claude to plan
/plan Add data augmentation pipeline for training images

# 4. Review the plan in docs/PLAN.md
# 5. Approve or request changes
# 6. Switch back to normal mode (Shift+Tab)

# 7. Sanity check the first milestone
/sanity-check M1: basic augmentation transforms

# 8. Implement
/implement M1: basic augmentation transforms

# 9. Review
/review data augmentation pipeline

# 10. Document
/document M1 completion - basic augmentation transforms

# 11. Commit
git add -A && git commit -m "feat: add basic data augmentation transforms"
```

### Picking up where you left off

```bash
# Resume most recent session
claude -c

# Or start fresh but check progress first
claude
/progress
```

Claude reads `CLAUDE.md` automatically. If you wrote plans to `docs/PLAN.md`
and progress to `docs/PROGRESS.md`, Claude can read those to pick up context
even in a fresh session.

### Debugging a problem

```
/debug Training loss is NaN after epoch 3

# Claude will:
# 1. Ask to reproduce (or check logs)
# 2. List hypotheses (gradient explosion, bad LR, data issue, etc.)
# 3. Test each one systematically
# 4. Fix root cause
```

### Quick code review before PR

```
/review changes in src/models/ and src/training/
```

### Context management

```
# When switching to a different part of the project
/clear

# When context is getting long (Claude gets slow or repetitive)
/compact

# When an approach isn't working and you want to start over
Esc+Esc → "Restore code and conversation"
```

---

## 6. Tips from Production Usage

### Things that actually matter

1. **CLAUDE.md compounds.** Every time Claude does something wrong, add a line
   to prevent it. After 2 weeks, Claude barely makes mistakes on your project.

2. **Plan mode before everything.** The 5 minutes you spend planning saves
   hours of debugging. This is not optional.

3. **One feature per session.** Don't carry context from task A into task B.
   Use `/clear` aggressively.

4. **Write plans to files, not just chat.** `docs/PLAN.md` survives across
   sessions. Chat history doesn't.

5. **Small milestones.** If a milestone takes more than ~30 minutes, break it
   smaller. Smaller chunks = fewer compounding errors.

6. **Test stubs first.** Writing test signatures before implementation forces
   you to think about interfaces and edge cases upfront.

### Things that DON'T matter (don't waste time on)

- Installing 10+ MCP servers (diminishing returns after 2-3)
- Elaborate agent swarm topologies (overkill for solo dev)
- Spending hours perfecting CLAUDE.md before starting (iterate as you go)
- Complex hook chains (start with zero hooks, add when you feel pain)

### When Claude goes off the rails

Signs that Claude is lost:
- Same error appearing after 2+ fix attempts
- Claude suggesting increasingly complex workarounds
- Responses getting longer and more defensive
- "Let me try a different approach" without explaining what changed

What to do:
1. `Esc+Esc` → rewind to before things went wrong
2. `/clear` to start fresh
3. Re-read the plan in `docs/PLAN.md`
4. Use `/debug` with the original problem statement
5. If still stuck: you probably have a wrong assumption. Go back to `/plan`.

---

## 7. Customizing for Your Project

### Adding project-specific commands

Create a markdown file in `.claude/commands/`:

```bash
# Example: a command for your specific test workflow
cat > .claude/commands/test-model.md << 'EOF'
# Test Model

Run the model test suite for: $ARGUMENTS

1. Activate conda environment
2. Run: python -m pytest tests/models/ -v -x
3. If tests pass, run a quick inference sanity check:
   python scripts/quick_inference.py --checkpoint latest
4. Report results: tests passed/failed + inference output looks reasonable
EOF
```

Now you can use `/test-model ViT encoder` in any session.

### Adding hooks

Edit `.claude/settings.json` or use the interactive `/hooks` command.

Common useful hooks:
- **PostToolUse on Write(*.py)**: run syntax check or formatter
- **Stop**: reminder to review/document before committing
- **SessionStart**: load today's date or other dynamic context

### Adapting CLAUDE.md for different project types

**For ML/DL projects** (like SMLM):
- Add dataset locations and formats
- Add training command templates with common config flags
- Add known hardware constraints (MPS limitations, GPU memory)
- Add "shapes cheat sheet" for tensor dimensions through the pipeline

**For web/app projects**:
- Add API endpoint conventions
- Add database schema overview
- Add deployment commands
- Add environment variable requirements

**For research projects**:
- Add paper references and key findings
- Add baseline numbers to beat
- Add experiment tracking conventions (W&B project name, etc.)

---

## File Structure Reference

```
your-project/
├── CLAUDE.md                          # Project constitution (Claude reads this every session)
├── .claude/
│   ├── settings.json                  # Hooks and permissions
│   ├── commands/                      # Your slash commands
│   │   ├── plan.md                    # /plan — design before coding
│   │   ├── sanity-check.md            # /sanity-check — pre-implementation validation
│   │   ├── implement.md               # /implement — controlled code generation
│   │   ├── review.md                  # /review — critical code review
│   │   ├── debug.md                   # /debug — evidence-based debugging
│   │   ├── document.md                # /document — update project docs
│   │   └── progress.md                # /progress — milestone tracking
│   └── skills/
│       └── project-workflow/
│           └── SKILL.md               # Auto-triggers on "let's build" type requests
├── docs/
│   ├── PLAN.md                        # Current plan (persists across sessions)
│   ├── PROGRESS.md                    # Milestone tracking
│   └── DECISIONS.md                   # Architecture Decision Records
├── src/                               # Your source code
├── tests/                             # Test files
├── configs/                           # Configuration files
└── README.md                          # Project README
```

---

## Quick Start Checklist

- [ ] Install Node.js 18+ and Claude Code (`npm install -g @anthropic-ai/claude-code`)
- [ ] Copy template files to your project root
- [ ] Edit CLAUDE.md with your project details
- [ ] Run `claude` in your project directory
- [ ] Type `/help` to verify commands are loaded
- [ ] Start your first feature with `/plan [description]`
- [ ] After a few sessions, add lines to CLAUDE.md for any repeated mistakes
- [ ] Commit `.claude/` and `docs/` to version control so teammates get the same setup
