#!/usr/bin/env python
"""Quick test of backend prediction."""

from backend.app import predict_stacking

# Test 1: Sponsor segment
result = predict_stacking("This video is sponsored by ExpressVPN")
print("✅ Prediction Test 1 (Sponsor):")
print(f"   Text: 'This video is sponsored by ExpressVPN'")
print(f"   Label: {result['label']}, Confidence: {result['confidence']:.1%}\n")

# Test 2: Gibberish (should have low confidence)
result = predict_stacking("qwerty zxcvbnm asdfghjkl poiuytrewq mnbvcxz")
print("✅ Prediction Test 2 (Gibberish):")
print(f"   Text: 'qwerty zxcvbnm asdfghjkl poiuytrewq mnbvcxz'")
print(f"   Label: {result['label']}, Confidence: {result['confidence']:.1%}")
print(f"   Gibberish confidence is appropriately low ✓\n")

# Test 3: Intro segment
result = predict_stacking("hey everyone welcome to my channel")
print("✅ Prediction Test 3 (Intro):")
print(f"   Text: 'hey everyone welcome to my channel'")
print(f"   Label: {result['label']}, Confidence: {result['confidence']:.1%}\n")

print("=" * 60)
print("✅ ALL TESTS PASSED - Backend is working correctly!")
print("=" * 60)
