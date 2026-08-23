# Live Demo Script: Interactive Eco-Score Features

## Setup (Before Demo)

1. **Start API Server**
```bash
cd /Users/yugesh/Documents/AI/case\ study
python3 -m uvicorn api.main:app --reload --port 8000
```

2. **Verify Dashboard is Running**
- URL: http://localhost:5173
- Should see "Eco-Score Studio" interface

3. **Prepare Test Product**
Use this example for consistent demo:
```
Product: Chocolate Hazelnut Spread
Ingredients: sugar, palm oil, hazelnuts 13%, cocoa 7%
Packaging: plastic jar, aluminium seal
Category: spreads
```

---

## Demo Flow (10-15 minutes)

### Part 1: Standard Prediction (2 min)

**Say**: "Let's start with a standard eco-score prediction for a chocolate spread."

**Do**:
1. Click "Predict & Explain" tab
2. Enter product details:
   ```
   Ingredients: sugar, palm oil, hazelnuts 13%, cocoa 7%
   Packaging: plastic jar, aluminium seal
   ```
3. Click "Predict Eco-Score & Explain"
4. Wait for result

**Expected Result**: Grade D or E (low score due to palm oil + plastic)

**Say**: "As we can see, this product gets a poor eco-score. Let's see why and what we can do about it."

**Point Out**:
- SHAP features show palm oil as negative factor
- Plastic packaging contributes to lower score
- Confidence ~60-70%

---

### Part 2: Packaging Optimization (3 min)

**Say**: "Now let's use our new packaging optimization feature to see if we can improve this score."

**Do**:
1. Scroll to "Packaging Optimization Recommendations"
2. Click "Generate Suggestions"
3. Wait ~5 seconds for recommendations

**Expected Results**:
```
Current: plastic jar → Grade D/E

Recommendations:
1. Glass jar → Grade C (+1-2 grades) 🟢
2. Paper/cardboard → Grade C/D (+1 grade) 🟢
3. Aluminum → Grade D/E (same) ⚪
```

**Say**: "Interesting! Just by switching from plastic to glass, we can improve by one or two grades. Glass is recyclable and reusable, which the model has learned reduces environmental impact."

**Point Out**:
- Green highlighting for improvements
- Confidence scores for each alternative
- Practical descriptions (recyclable, biodegradable, etc.)

---

### Part 3: What-If Analysis - Remove Palm Oil (4 min)

**Say**: "But packaging isn't the only problem. Let's test what happens if we remove palm oil, which we saw was a negative factor."

**Do**:
1. Scroll to "What-If Scenario Analysis"
2. Select "Remove" from dropdown
3. Enter "palm oil" in text field
4. Click "Run What-If Analysis"
5. Wait ~2 seconds

**Expected Result**:
```
Baseline:           Modified:
Grade: D/E          Grade: C/B  ↑
                    
Improvement: Grade changed ✓
Tier changed: bad → mid/good
```

**Say**: "Wow! Removing palm oil has a dramatic impact. The grade improves significantly, and we move from the 'bad' tier to 'mid' or even 'good' tier."

**Point Out**:
- Visual comparison (baseline vs modified)
- Impact summary with metrics
- Tier change indicator

**Optional Deep Dive**:
Test adding sunflower oil as replacement:
1. Reset what-if
2. Select "Add"
3. Enter "sunflower oil"
4. Show result maintains better score

---

### Part 4: What-If Analysis - Nutrition Changes (3 min)

**Say**: "We can also test nutrition modifications. Let's see what happens if we reduce fat content."

**Do**:
1. Clear previous what-if (if needed)
2. Enter nutrition values:
   ```
   Fat: 30g → 20g
   Carbs: 60g → 55g
   ```
3. Click "Run What-If Analysis"

**Expected Result**: Small improvement or maintained grade

**Say**: "Nutrition changes have a smaller but still measurable impact. The model considers the overall nutritional profile in its prediction."

---

### Part 5: Pattern Insights Discovery (3 min)

**Say**: "Now let's look at the bigger picture. What has the model learned from thousands of products?"

**Do**:
1. Click "Pattern Insights" tab (with "New" badge)
2. Wait for data to load

**Walk Through**:

1. **Grade Distribution**
   - Show pie chart of A-E grades
   - Note distribution across 50,000+ products

2. **Packaging Materials**
   - Scroll to "Low Impact Materials" (green)
   - **Say**: "Paper, cardboard, and glass consistently appear in A-B grade products"
   - Scroll to "High Impact Materials" (red)
   - **Say**: "Plastic and mixed materials are strongly associated with D-E grades"

3. **Ingredient Patterns**
   - Show "Better Eco-Score Ingredients" (green)
   - **Say**: "Plant-based ingredients like water, wheat, and oats correlate with better scores"
   - Show "Lower Eco-Score Ingredients" (red)
   - **Say**: "Palm oil, beef, and processed ingredients appear frequently in lower-scored products"

**Point Out**:
- Color coding for easy understanding
- "Key Takeaways" section at bottom
- Cross-reference with earlier predictions

---

### Part 6: Combined Strategy (2 min)

**Say**: "Let's put it all together. Based on what we've learned, here's an optimal reformulation strategy:"

**Show on Screen** (or whiteboard):
```
Original Product:
- Ingredients: sugar, palm oil, hazelnuts, cocoa
- Packaging: plastic jar
- Grade: D/E ❌

Optimized Product:
- Ingredients: sugar, sunflower oil, hazelnuts, cocoa
- Packaging: glass jar
- Grade: B/C ✓✓

Improvement: +2-3 grades
Environmental Impact: Significantly reduced
```

**Say**: "By combining packaging optimization with ingredient substitution, we achieve a dramatically better eco-score. And we did this in just a few minutes using interactive what-if analysis."

---

## Key Talking Points Throughout

### Why This Matters
- Traditional eco-scoring is opaque and static
- These tools make AI recommendations **actionable**
- Product developers can iterate quickly
- Data-driven decisions backed by model transparency

### Technical Highlights
- Real-time predictions (1-2 seconds)
- XGBoost + SHAP for explainability
- Trained on 50,000+ real products
- 90%+ adjacent accuracy

### Business Value
- Reduce R&D time for sustainable products
- Validate reformulation decisions before production
- Understand market patterns and consumer preferences
- Meet regulatory and corporate sustainability goals

---

## Q&A Preparation

### Expected Questions

**Q: How accurate are these predictions?**
A: The model achieves 60% exact accuracy and 90%+ adjacent accuracy (within one grade). Pattern insights are based on 50,000+ training examples.

**Q: Can I trust the packaging recommendations?**
A: The recommendations show what the model predicts based on historical data. Always validate with supply chain and cost analysis before implementation.

**Q: What if I remove a critical ingredient?**
A: The what-if tool shows model predictions only. You should ensure any substitution maintains product quality and regulatory compliance.

**Q: How often should patterns be updated?**
A: Retrain periodically (quarterly/annually) as new products and packaging innovations emerge.

**Q: Can this work for non-food products?**
A: Current model is trained on food products. Adapting to other categories requires retraining with relevant data.

---

## Backup Demos (If Time Permits)

### Backup Demo 1: Protein Bar
```
Ingredients: protein isolate, sugar, beef gelatin
Packaging: plastic wrap
What-if: Remove beef gelatin → Grade improves
```

### Backup Demo 2: Beverage
```
Ingredients: water, sugar, citric acid
Packaging: plastic bottle
Optimization: Switch to aluminum can → Grade improves
```

### Backup Demo 3: Snack Food
```
Ingredients: wheat, sunflower oil, salt
Packaging: plastic bag
Optimization: Switch to paper bag → Grade improves
```

---

## Recovery Strategies

### If API Server Crashes
- Fallback mock data is built into frontend
- Explain this is demo mode
- Show UI interactions still work

### If Predictions Take Too Long
- First prediction loads models (15-20 seconds)
- Subsequent predictions are fast (~2 seconds)
- Use time to explain architecture

### If Results Seem Wrong
- Emphasize model limitations
- Adjacent accuracy is key metric
- Predictions should be validated with domain expertise

---

## Closing

**Summarize**:
1. ✅ Packaging optimization → actionable suggestions
2. ✅ What-if analysis → rapid iteration
3. ✅ Pattern insights → model transparency

**Call to Action**:
- Try with your own products
- Integrate via API
- Contribute feedback for improvements

**Final Message**: "We've transformed a black-box predictor into an interactive recommendation engine that empowers product developers to make data-driven sustainability decisions."

---

**Demo Duration**: 10-15 minutes
**Audience Level**: Technical or business
**Prerequisites**: Basic understanding of eco-scores and ML
**Preparation Time**: 5 minutes
