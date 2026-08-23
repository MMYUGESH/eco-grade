# User Guide: Interactive Eco-Score Features

## Quick Start Guide

### Feature 1: Packaging Optimization

**Purpose**: Get automatic suggestions for packaging materials that can improve your eco-score.

**How to Use:**
1. Navigate to the **"Predict & Explain"** tab
2. Enter your product details (ingredients, packaging, etc.)
3. Click **"Predict Eco-Score & Explain"**
4. Scroll down to the **"Packaging Optimization Recommendations"** card
5. Click **"Generate Suggestions"**
6. Review the top 5 recommended packaging alternatives

**What You'll See:**
```
Current: Plastic bottle → Grade E (37.4%)

Recommendations:
✓ Glass (reusable, recyclable) → Grade C (+2 grades) ✅
✓ Paper/Cardboard → Grade D (+1 grade)
✗ Mixed materials → Grade E (same)
```

**Color Coding:**
- 🟢 **Green**: Improves grade (TrendingUp icon)
- ⚪ **Gray**: Maintains grade (Minus icon)  
- 🔴 **Red**: Worsens grade (TrendingDown icon)

---

### Feature 2: What-If Scenario Analysis

**Purpose**: Test how changes to ingredients or nutrition affect your eco-score.

**How to Use:**

#### Option A: Remove/Add Ingredients
1. After getting a prediction, scroll to **"What-If Scenario Analysis"**
2. Select **"Remove"** or **"Add"** from dropdown
3. Enter ingredient name (e.g., "palm oil")
4. Click **"Run What-If Analysis"**

**Example Results:**
```
Baseline:           Modified:
Grade: E            Grade: C  ↑
82% confidence      69% confidence

Impact: Grade improved ✓
Confidence delta: -13%
Tier changed: bad → mid
```

#### Option B: Modify Nutrition Values
1. In the same section, enter new nutrition values:
   - Protein (g)
   - Fat (g)
   - Carbs (g)
   - Energy (kcal)
2. Click **"Run What-If Analysis"**
3. Compare baseline vs. modified predictions

**Pro Tips:**
- You can combine ingredient changes with nutrition changes
- Use the ❌ button to clear individual nutrition fields
- Try multiple scenarios to find optimal formulation

---

### Feature 3: Pattern Insights Dashboard

**Purpose**: Learn what the model has discovered about ingredients and packaging.

**How to Access:**
1. Click the **"Pattern Insights"** tab in main navigation (marked with "New" badge)
2. Explore three main sections:
   - Grade Distribution Summary
   - Packaging Materials Impact
   - Ingredient Impact Patterns

**What You'll Learn:**

#### Top Packaging Materials (Grades A-B)
- Paper, cardboard, glass
- Associated with **low environmental impact**
- Found in products scoring A or B grades

#### Middle Packaging Materials (Grade C)
- Aluminum, metal
- Associated with **moderate impact**
- Common in C-grade products

#### Low Packaging Materials (Grades D-E)
- Plastic, mixed materials
- Associated with **high environmental impact**
- Frequently appear in D and E products

#### Ingredient Patterns
Similarly organized into three tiers:
- **Top**: Water, wheat, oats, vegetables (A-B grades)
- **Middle**: Sugar, salt (C grade)
- **Low**: Palm oil, beef, processed ingredients (D-E grades)

**Key Takeaways Section:**
The dashboard includes actionable insights like:
- "Paper/cardboard packaging consistently correlates with better eco-scores"
- "Plant-based ingredients are more frequently found in high-scoring products"
- "Plastic packaging and palm oil are strong indicators of lower performance"

---

## Real-World Examples

### Example 1: Chocolate Spread Reformulation

**Initial Product:**
```
Ingredients: sugar, palm oil, hazelnuts, cocoa
Packaging: plastic bottle
Result: Grade E (37.4% confidence)
```

**Step 1: Packaging Optimization**
- Click "Generate Suggestions"
- Best alternative: Glass jar
- New prediction: Grade C
- **Improvement: +2 grades**

**Step 2: Ingredient What-If**
- Remove "palm oil"
- Add "sunflower oil" (separate test)
- Result: Grade improves to C
- Confidence increases to 69%

**Final Product:**
```
Ingredients: sugar, sunflower oil, hazelnuts, cocoa
Packaging: glass jar
Result: Grade C (high confidence)
Improvement: E → C (+2 grades total)
```

---

### Example 2: Protein Bar Optimization

**Initial Product:**
```
Ingredients: protein isolate, sugar, beef gelatin
Packaging: plastic wrap
Nutrition: 22g protein, 15g fat
Grade: D
```

**What-If Tests:**
1. **Remove beef gelatin**
   - Result: Grade improves to C
   - Insight: Animal-derived ingredients impact score

2. **Reduce protein to 15g**
   - Result: Grade stays C
   - Confidence decreases slightly
   - Trade-off: nutrition vs. environment

3. **Change to paper packaging**
   - Result: Grade improves to B
   - **Best combined strategy**: Remove gelatin + paper wrap = Grade B

---

## Tips for Best Results

### Packaging Optimization
- ✅ **Do**: Test on products with high-impact packaging (plastic, mixed materials)
- ✅ **Do**: Consider recyclability and reusability scores
- ❌ **Don't**: Ignore cost implications of suggested alternatives
- ❌ **Don't**: Make changes without testing supply chain feasibility

### What-If Analysis
- ✅ **Do**: Test multiple scenarios to find best combination
- ✅ **Do**: Use realistic nutrition values based on actual products
- ✅ **Do**: Remove high-impact ingredients shown in Pattern Insights
- ❌ **Don't**: Remove essential ingredients without viable substitutes
- ❌ **Don't**: Make extreme nutrition changes that compromise product integrity

### Pattern Insights
- ✅ **Do**: Use as a guide for formulation strategy
- ✅ **Do**: Cross-reference with SHAP explanations from predictions
- ✅ **Do**: Look for common patterns across your product category
- ❌ **Don't**: Treat patterns as absolute rules (context matters)
- ❌ **Don't**: Ignore SHAP feature attributions for specific products

---

## Understanding the Results

### Grade Improvement Levels
- **+2 grades**: Major improvement (e.g., E→C, D→B)
- **+1 grade**: Moderate improvement (e.g., D→C, C→B)
- **0 grades**: No change (consider other modifications)
- **-1 or worse**: Worsens score (avoid this change)

### Confidence Interpretation
- **>80%**: High confidence - model is very certain
- **60-80%**: Good confidence - reliable prediction
- **40-60%**: Moderate confidence - consider multiple factors
- **<40%**: Low confidence - results may vary with slight changes

### Tier Changes
- **bad → mid**: Significant positive impact
- **bad → good**: Exceptional improvement
- **mid → good**: Good progress toward sustainability
- **Downward tier change**: Avoid this modification

---

## Troubleshooting

### "No recommendations available"
- Your current packaging may already be optimal
- Try with different product formulations

### "What-if analysis failed"
- Check that ingredient name exactly matches what's in the formulation
- Ensure nutrition values are realistic (e.g., protein ≤ 100g per 100g)

### "Pattern insights not loading"
- Ensure API server is running
- Check browser console for errors
- Fallback data will display if server unavailable

### API Server Not Running
```bash
# Start the server
cd /Users/yugesh/Documents/AI/case\ study
python3 -m uvicorn api.main:app --reload --port 8000
```

### Dashboard Not Running
```bash
# Start the dashboard
cd eco-score-dashboard
npm run dev
```

---

## API Integration

### For Developers

If you want to integrate these features into your own applications:

#### Packaging Optimization
```bash
curl -X POST http://localhost:8000/optimize-packaging \
  -H "Content-Type: application/json" \
  -d '{
    "ingredients": "your ingredients",
    "packaging": "current packaging"
  }'
```

#### What-If Analysis
```bash
curl -X POST http://localhost:8000/what-if \
  -H "Content-Type: application/json" \
  -d '{
    "ingredients": "your ingredients",
    "packaging": "your packaging",
    "modifications": {
      "remove_ingredient": "palm oil"
    }
  }'
```

#### Pattern Insights
```bash
curl http://localhost:8000/patterns/insights
```

---

## Keyboard Shortcuts

- **Tab**: Navigate between input fields
- **Enter**: Submit prediction (when in text input)
- **Esc**: Close expanded sections

---

## Support & Feedback

For questions or feature requests, refer to:
- Technical documentation: `FEATURE_IMPLEMENTATION_SUMMARY.md`
- API documentation: `http://localhost:8000/docs` (when server running)
- Main README: `README.md` (if available)

---

## Version History

- **v1.0** (Current): Initial release with three interactive features
  - Packaging optimization engine
  - What-if scenario analysis
  - Pattern insights dashboard

---

**Happy optimizing! 🌱**
